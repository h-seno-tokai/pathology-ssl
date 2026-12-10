import functools
import io
import math
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, JpegImagePlugin

from pathssl.data.core.layout import read_json
from pathssl.data.masks.geometry import BACKGROUND, TISSUE, canvas_size
from pathssl.data.tiles import render, slide as slide_module
from pathssl.data.tiles.align import (
    PEN,
    AlignParams,
    align_params_of_recipe,
    align_rule,
    background_spread,
    channel_correlations,
    check_alignment,
    mark_align_rule,
    otsu_threshold,
    recall_shortfalls,
    tissue_variants,
)
from pathssl.data.tiles.render import TileJob, TileParams
from pathssl.data.tiles.slide import (
    SlideHandle,
    band_rows,
    choose_level,
    open_slide,
    pick_analysis_level,
    read_overview,
    read_size,
    to_rgb_on_white,
    ycc_to_rgb,
)
from tests.data.support.tiff_builder import blocky_image, build_pyramid_svs, build_tiled_svs, synth_tissue_image

# --------------------------------------------------------------------------- 純粋な計算


@pytest.mark.parametrize(
    "downsamples, mpp0, target, slack, level",
    [
        ((1.0, 4.0, 16.0), 0.25, 0.25, 1.0, 0),  # 0.25 ちょうど
        ((1.0, 4.0, 16.0), 0.25, 0.5, 1.0, 0),  # レベル 1 は 1.0 で粗すぎる
        ((1.0, 4.0, 16.0), 0.25, 1.0, 1.0, 1),  # 4.0 × 0.25 = 1.0 ちょうど（丸め誤差は許す）
        ((1.0, 4.0, 16.0), 0.25, 2.0, 1.0, 1),  # レベル 2 は 4.0 で粗すぎる
        ((1.0, 4.0, 16.0), 0.25, 8.0, 1.0, 2),
        ((1.0, 4.001064816756583, 16.0), 0.2527, 1.0, 1.0, 0),  # 実際の DICOM: 4.0011 × 0.2527 = 1.0111 > 1.0 → レベル 0
        ((1.0, 4.001064816756583, 16.0), 0.2527, 1.0, 1.02, 1),  # slack 1.02 なら 1.011 を許す
        ((1.0, 4.0, 16.0), 0.2527, 0.25, 1.0, 0),  # 目標より粗いスライド: どれも満たさない → レベル 0
        ((1.0, 4.0, 16.0), 0.5, 0.25, 1.0, 0),
        ((1.0, 4.0, 16.0), 0.25 * (1 + 1e-12), 1.0, 1.0, 1),  # 浮動小数の誤差は許す
        ((16.0, 1.0, 4.0), 0.25, 1.0, 1.0, 2),  # 並びが昇順でなくても最も粗いものを選ぶ
    ],
)
def test_choose_level(downsamples, mpp0, target, slack, level):
    assert choose_level(downsamples, mpp0, target, slack) == level


@pytest.mark.parametrize(
    "side0, ds, expected",
    [(392.0, 1.0, 392), (387.8, 1.0, 388), (1568.0, 4.0, 392), (1568.0000000000002, 4.0, 392), (1551.2, 4.001064816756583, 388), (3102.6, 4.001, 776), (0.4, 1.0, 1)],
)
def test_read_size_is_ceil_with_tolerance_for_float_noise(side0, ds, expected):
    assert read_size(side0, ds) == expected


def test_tile_key_format_has_no_dots():
    sid = "0a1b2c3d-1111-2222-3333-444455556666"
    assert render.tile_key(sid, "m050", 12345, 678) == f"{sid}_m050_12345_678"
    assert render.tile_key(sid, "m025", np.int64(5), np.int64(0)) == f"{sid}_m025_5_0"
    with pytest.raises(ValueError):
        render.tile_key("a.b", "m050", 1, 2)


def test_rgba_is_composited_on_white():
    img = Image.new("RGBA", (4, 2), (10, 20, 30, 255))
    assert to_rgb_on_white(img).getpixel((0, 0)) == (10, 20, 30)  # 不透明なら変換だけ
    img.putpixel((1, 0), (0, 0, 0, 0))  # 透明（範囲外）
    img.putpixel((2, 0), (100, 100, 100, 128))  # 半透明
    out = to_rgb_on_white(img)
    assert out.mode == "RGB" and out.getpixel((1, 0)) == (255, 255, 255) and out.getpixel((0, 0)) == (10, 20, 30)
    assert 170 < out.getpixel((2, 0))[0] < 185  # 100 × 0.5 + 255 × 0.5 ≈ 177


def test_jpeg_is_q90_420_deterministic_and_decodes_to_the_same_size():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (392, 392, 3), dtype=np.uint8), "RGB")
    a, b = render.encode_jpeg(img), render.encode_jpeg(img)
    assert a == b
    im = Image.open(io.BytesIO(a))
    assert im.size == (392, 392) and im.mode == "RGB"
    assert JpegImagePlugin.get_sampling(im) == 2  # 4:2:0
    assert im.quantization[0][0] == 3  # 品質 90 の輝度の量子化表の先頭（標準の 16 を品質 90 で縮めた値）
    q50 = Image.open(io.BytesIO(render.encode_jpeg(img, quality=50)))
    assert q50.quantization[0][0] == 16


def test_otsu_threshold_separates_two_modes():
    hist = np.zeros(256)
    hist[10] = 900
    hist[200] = 100
    t = otsu_threshold(hist)
    assert 10 <= t < 200
    assert otsu_threshold(np.zeros(256)) == 0


def test_tissue_variants_find_the_pink_ellipse_on_white():
    img = synth_tissue_image(600, 400)
    variants, thr = tissue_variants(img)
    expected = math.pi * (0.35 * 600) * (0.35 * 400) / (600 * 400)
    assert set(variants) == {"sat", "hue", "loose"} and 0 <= thr < 255
    for name, t in variants.items():
        assert t.shape == (400, 600) and abs(t.mean() - expected) < 0.02, name  # ピンクの組織は色相の絞り込みで消えない


def test_hue_gate_drops_blue_ink_and_its_threshold_ignores_the_ink():
    arr = np.full((300, 300, 3), 250, np.uint8)
    arr[20:120, 20:120] = (215, 160, 190)  # 薄いピンク（エオジン）
    arr[20:120, 180:280] = (110, 70, 150)  # 紫（ヘマトキシリン）
    arr[160:280, 20:280] = (90, 130, 215)  # 青のインク（大きな面積）
    variants, _ = tissue_variants(Image.fromarray(arr, "RGB"))
    sat, hue, loose = variants["sat"], variants["hue"], variants["loose"]
    assert sat[200, 100] and not hue[200, 100] and not loose[200, 100]  # インクは sat だけに入る
    assert hue[50, 50] and hue[50, 230] and loose[50, 50]
    # インクがあると sat のしきい値は押し上げられ，薄いピンクが欠ける（hue ではそうならない）
    assert not sat[50, 50] or hue[50, 50]


def test_ycc_conversion_round_trips_and_is_applied_before_compositing():
    rng = np.random.default_rng(0)
    rgb = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8), "RGB")
    as_ycc = Image.merge("RGB", rgb.convert("YCbCr").split())  # 成分を YCbCr のまま RGB として持っている状態（OpenSlide が返すもの）
    fixed = ycc_to_rgb(as_ycc)
    assert np.abs(np.asarray(fixed).astype(int) - np.asarray(rgb).astype(int)).max() <= 3
    # 白（Y = 255，Cb = Cr = 128）は無彩色になる．範囲外（透明）は白に重なる
    img = Image.new("RGBA", (4, 1), (255, 128, 128, 255))
    img.putpixel((3, 0), (0, 0, 0, 0))
    out = to_rgb_on_white(img, ycc=True)
    assert out.getpixel((0, 0)) == (255, 255, 255) or max(out.getpixel((0, 0))) - min(out.getpixel((0, 0))) <= 2
    assert out.getpixel((3, 0)) == (255, 255, 255)
    assert to_rgb_on_white(img).getpixel((0, 0)) == (255, 128, 128)  # ycc なしならそのまま


def test_background_spread_is_small_for_white_and_large_for_a_colour_cast():
    white = Image.new("RGB", (100, 100), (245, 245, 243))
    assert background_spread(white) <= 3
    cast = Image.new("RGB", (100, 100), (244, 127, 127))
    assert background_spread(cast) > 100


def test_channel_correlations_tell_a_natural_image_from_ycc_stored_as_rgb():
    base = synth_tissue_image(300, 200)
    rg, gb = channel_correlations(base)
    assert rg > 0.85 and gb > 0.85
    as_ycc = Image.merge("RGB", base.convert("YCbCr").split())
    rg, gb = channel_correlations(as_ycc)
    assert rg < 0.3
    assert channel_correlations(Image.new("RGB", (50, 50), (200, 100, 50))) == (1.0, 1.0)  # 一様なら判定しない


def test_pick_analysis_level():
    dims = [(100000, 80000), (25000, 20000), (6250, 5000), (1560, 1250), (780, 625)]
    assert pick_analysis_level(dims, 1000) == 3
    assert pick_analysis_level(dims, 5000) == 2
    assert pick_analysis_level(dims, 200000) == 0  # どれも届かなければレベル 0
    assert pick_analysis_level([(800, 600)], 1000) == 0


# --------------------------------------------------------------------------- 実際の（合成した）SVS を OpenSlide で開く


@functools.lru_cache(maxsize=8)
def _cached_svs(width, height, mpp, kw_items):
    return build_pyramid_svs(width, height, mpp=mpp, **dict(kw_items))


def write_svs(tmp_path, name, width, height, mpp, **kw):
    data, base = _cached_svs(width, height, mpp, tuple(sorted(kw.items())))
    path = tmp_path / name
    path.write_bytes(data)
    return path, base


@pytest.mark.slow
def test_render_tile_matches_the_source_image_at_each_level(tmp_path):
    path, base = write_svs(tmp_path, "a.svs", 4096, 3072, 0.5)
    slide = open_slide(path)
    try:
        p = TileParams()
        assert slide.level_downsamples[1] == 4.0
        # 目標 0.5 µm（side0 = 392，レベル 0 を等倍）
        jpeg = render.render_tile(slide, 1000, 800, 392.0, 0, 1.0, p)
        im = Image.open(io.BytesIO(jpeg))
        assert im.size == (392, 392)
        ref = base.crop((1000, 800, 1392, 1192))
        assert np.abs(np.asarray(im).astype(int) - np.asarray(ref).astype(int)).mean() < 6
        # 目標 1.0 µm（side0 = 784，レベル 0 から LANCZOS で半分に）
        im = Image.open(io.BytesIO(render.render_tile(slide, 1000, 800, 784.0, 0, 1.0, p)))
        ref = base.crop((1000, 800, 1784, 1584)).resize((392, 392), Image.LANCZOS)
        assert np.abs(np.asarray(im).astype(int) - np.asarray(ref).astype(int)).mean() < 6
        # 目標 2.0 µm（side0 = 1568，レベル 1 を等倍: 392 px を読む）
        im = Image.open(io.BytesIO(render.render_tile(slide, 1000, 800, 1568.0, 1, 4.0, p)))
        ref = base.crop((1000, 800, 2568, 2368)).resize((392, 392), Image.LANCZOS)
        assert np.abs(np.asarray(im).astype(int) - np.asarray(ref).astype(int)).mean() < 8
    finally:
        slide.close()


# --- タイルの中身の位置と縮め方（位置を符号化したテクスチャを，独立に求めた期待値と突き合わせる）


@functools.lru_cache(maxsize=4)
def _blocky_svs(width, height):
    """16 px のランダムな色のブロックの画像から作った SVS（タイルの JPEG は品質 100・4:4:4 で，保存の損失を小さくしておく）．"""
    base = blocky_image(width, height)
    data, _ = build_pyramid_svs(width, height, mpp=0.5, quality=100, subsampling=0, base=base)
    return data, base


def _jpeg_q90(img: Image.Image) -> Image.Image:
    """本番と同じ設定（品質 90，クロマ 4:2:0）で符号化して読み戻す（PIL を直接使う）．期待値にも同じ損失をかけて，位置と縮め方の差だけを残す．"""
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90, subsampling="4:2:0")
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def _mad(a, b) -> float:
    return float(np.abs(np.asarray(a).astype(int) - np.asarray(b).astype(int)).mean())


def _expected_tile(base, x, y, side0, resample=Image.LANCZOS):
    """レベル 0 の画像から求めた期待値: ``ceil(side0)`` px 四方を切り出し，その左上の ``side0`` px 四方を 392 px に縮める．"""
    n = math.ceil(side0 - 1e-6)
    crop = base.crop((x, y, x + n, y + n))
    return _jpeg_q90(crop.resize((392, 392), resample, box=(0.0, 0.0, side0, side0)))


def _best_integer_shift(actual, base, x, y, side0, search=2):
    """期待値の切り出し位置を出力の整数 px ずらして，最も合うずれ ``(dx, dy)`` とずれなしの誤差を返す．"""
    step = side0 / 392
    scores = {}
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            box = (x + dx * step, y + dy * step, x + dx * step + side0, y + dy * step + side0)
            scores[(dx, dy)] = _mad(actual, _jpeg_q90(base.resize((392, 392), Image.LANCZOS, box=box)))
    return min(scores, key=scores.get), scores[(0, 0)]


# (名前，幅，高さ，x，y，side0，レベル，読んだ領域を縮める（read_size が 392 でない）か)
TILE_GEOMETRY_CASES = [
    ("level1-exact", 4096, 3072, 1000, 800, 1568.0, 1, False),  # レベル 1 を 392 px そのまま
    ("level1-exact-far", 4096, 3072, 2296, 1300, 1568.0, 1, False),
    ("level0-half", 4096, 3072, 1000, 800, 784.0, 0, True),  # レベル 0 の 784 px を 392 px に
    ("level0-fractional", 4096, 3072, 1001, 801, 387.8, 0, True),  # 388 px を読んで 387.8 px だけを使う
    ("level1-resized", 4096, 3072, 1000, 800, 1615.2, 1, True),  # レベル 1 の 404 px を 392 px に
    ("floor-sized-left", 8189, 6141, 1000, 800, 1568.0, 1, False),  # レベルの大きさが 幅 // 4（8189 は 4 で割り切れない）
    ("floor-sized-right", 8189, 6141, 6389, 1300, 1568.0, 1, False),
]


@pytest.mark.parametrize("name, width, height, x, y, side0, level, resized", TILE_GEOMETRY_CASES, ids=[c[0] for c in TILE_GEOMETRY_CASES])
def test_tile_content_matches_an_independent_reference_in_position_and_filter(tmp_path, name, width, height, x, y, side0, level, resized):
    data, base = _blocky_svs(width, height)
    path = tmp_path / "b.svs"
    path.write_bytes(data)
    slide = open_slide(path)
    try:
        ds = slide.level_downsamples[level]
        ds1 = slide.level_downsamples[1]
        assert (ds1 == 4.0) if width % 4 == 0 else (4.0 < ds1 < 4.001)  # 切り捨てで作ったレベルの縮小率は 4 より少し大きい
        actual = Image.open(io.BytesIO(render.render_tile(slide, x, y, side0, level, ds, TileParams()))).convert("RGB")
    finally:
        slide.close()
    # 位置: 期待値を出力の整数 px ずらして，最も合うのはずれなし．1 px ずれると誤差は 20 前後まで悪くなる（読み出しの位置の誤りを検出する）
    shift, err = _best_integer_shift(actual, base, x, y, side0)
    assert shift == (0, 0) and err < 6.0, (shift, err)
    if resized:
        # 縮め方: LANCZOS の期待値に，LANCZOS と BILINEAR の差の 6 割より近い（BILINEAR の出力ならこの差と同じだけ離れる）
        expected = _expected_tile(base, x, y, side0)
        bilinear = _expected_tile(base, x, y, side0, Image.BILINEAR)
        gap = _mad(expected, bilinear)
        assert _mad(actual, expected) < 0.6 * gap and _mad(actual, expected) < _mad(actual, bilinear), (_mad(actual, expected), gap)


def test_openslide_reads_level_k_at_the_position_the_readme_documents(tmp_path):
    """README の「レベル k から読むときの位置のずれ」の確認．レベルの大きさが 幅 // 4 で内容がちょうど 4 分の 1 の縮小のスライドを
    OpenSlide で読むと，``x × (1/4 − 1/ds)`` レベル 1 px だけ左にずれる．読む位置を補正するときは，この試験と README を一緒に直す．"""
    w, h = 16379, 2047  # どちらも 4 で割った余りが 3．細長いのでずれが見えやすい
    base = blocky_image(w, h, 16)
    levels = [base] + [base.crop((0, 0, (w // f) * f, (h // f) * f)).reduce(f) for f in (4, 16)]
    path = tmp_path / "nominal.svs"
    path.write_bytes(build_tiled_svs(levels, tile=256, mpp=0.5, quality=100, subsampling=0))
    slide = open_slide(path)
    try:
        assert slide.level_dimensions[1] == (w // 4, h // 4)
        ds = slide.level_downsamples[1]
        assert ds == pytest.approx((w / (w // 4) + h / (h // 4)) / 2)  # 幅の比と高さの比の平均（4.003302）
        for x in (0, 4096, 15776):  # 4 の倍数（レベル 1 の整数の位置）
            got = slide.read_region((x, 300), 1, (96, 96)).convert("RGB")
            predicted = x * (1 / 4 - 1 / ds)
            errors = {}
            for dx in range(-8, 9):
                u = x // 4 + dx
                if 0 <= u and u + 96 <= levels[1].size[0]:
                    errors[dx] = _mad(got, levels[1].crop((u, 75, u + 96, 171)))
            shift = min(errors, key=errors.get)
            assert abs(shift + predicted) <= 0.6, (x, shift, predicted)  # 左へ predicted px
        assert 15776 * (1 / 4 - 1 / ds) > 3  # 最も右の例では 3 px を超える（右端のずれの上限の式: (k − 1)/(2k) × (1 + 幅/高さ) ≈ 3.4）
    finally:
        slide.close()


def test_render_tile_outside_the_slide_is_white(tmp_path):
    path, _ = write_svs(tmp_path, "a.svs", 1024, 1024, 0.5)
    slide = open_slide(path)
    try:
        im = Image.open(io.BytesIO(render.render_tile(slide, 900, 900, 392.0, 0, 1.0, TileParams())))
        arr = np.asarray(im)
        assert arr[300:, 300:].min() > 245  # スライドの外は白
    finally:
        slide.close()


@pytest.mark.slow
def test_read_overview_whole_level_and_banded_reduction_agree(tmp_path):
    path, base = write_svs(tmp_path, "a.svs", 4096, 3072, 0.5, factors=(1, 4, 16))
    slide = open_slide(path)
    try:
        img, sx, sy, bad = read_overview(slide, 1, 4096)
        assert img.size == (1024, 768) and sx == pytest.approx(4.0) and sy == pytest.approx(4.0) and bad == 0
        banded, bsx, bsy, bad2 = read_overview(slide, 1, 300)  # 長辺 1024 > 300 → 4 倍に縮める
        assert bad2 == 0 and banded.size == (256, 192) and bsx == pytest.approx(16.0) and bsy == pytest.approx(16.0)
        ref = img.reduce(4)
        assert np.abs(np.asarray(banded).astype(int) - np.asarray(ref).astype(int)).mean() < 3
    finally:
        slide.close()


def test_band_rows_keep_a_wide_band_under_the_pixel_limit_and_a_multiple_of_the_reduction():
    assert band_rows(8000, 2) == 512  # 普通のスライド: 256 * f のまま
    assert band_rows(1000, 4, max_pixels=10**9) == 1024
    wide = band_rows(212_906, 67)  # ピラミッドのない 58 Gpx のスライド（幅 21 万 px）: 1 帯を 64 Mpx 以内にする
    assert wide == 268 and wide % 67 == 0 and 212_906 * wide <= slide_module.MAX_BAND_PIXELS
    assert 212_906 * 256 * 67 > 50 * slide_module.MAX_BAND_PIXELS  # 以前の帯（256 * f 行）なら 3.6 Gpx（RGBA で 14 GB）を 1 度に読んだ
    assert band_rows(10**9, 5) == 5  # どんなに広くても最低 f 行


def test_a_narrow_band_gives_exactly_the_same_overview_as_whole_bands(tmp_path, monkeypatch):
    path, _ = write_svs(tmp_path, "a.svs", 4096, 3072, 0.5, factors=(1, 4, 16))
    slide = open_slide(path)
    try:
        whole, sx, sy, bad = read_overview(slide, 1, 300)  # 長辺 1024 > 300 → 4 倍に縮める（1 帯）
        monkeypatch.setattr(slide_module, "MAX_BAND_PIXELS", 20_000)  # 幅 1024 で 16 行ずつの帯になる
        assert band_rows(1024, 4) == 16
        narrow, nsx, nsy, nbad = read_overview(slide, 1, 300)
        assert bad == nbad == 0 and (sx, sy) == (nsx, nsy) and whole.size == narrow.size == (256, 192)
        assert np.array_equal(np.asarray(whole), np.asarray(narrow))  # 帯の境目は縮小率の倍数なので，縮めた結果は帯の高さに依らない
    finally:
        slide.close()


# --------------------------------------------------------------------------- 位置合わせ


def indicator(base: Image.Image) -> np.ndarray:
    return np.asarray(base).min(axis=2) < 250


def make_mask(base, size, *, shift=(0.0, 0.0), pad_right=0, pad_bottom=0):
    """合成の組織を ``size``（幅，高さ）に縮めたマスク（組織 1，背景 7，余白 0）．"""
    ind = Image.fromarray((indicator(base) * 255).astype(np.uint8), "L").resize(size, Image.NEAREST)
    arr = np.where(np.asarray(ind) > 0, TISSUE, BACKGROUND).astype(np.uint8)
    dx, dy = int(shift[0] * size[0]), int(shift[1] * size[1])
    arr = np.roll(arr, (dy, dx), axis=(0, 1))
    if pad_right:
        arr[:, size[0] - pad_right :] = 0
    if pad_bottom:
        arr[size[1] - pad_bottom :, :] = 0
    return Image.fromarray(arr, "L")


def test_alignment_iou_is_high_when_the_mask_matches_and_low_when_shifted(tmp_path):
    path, base = write_svs(tmp_path, "a.svs", 4096, 3072, 0.5)
    slide = open_slide(path)
    try:
        params = AlignParams(min_side=500)
        good = check_alignment(slide, make_mask(base, (2048, 1536)), mpp0=0.5, mask_mpp=1.0, params=params)
        assert good.geometry == "patch_grid" and good.exact is True and good.valid == good.grid
        assert good.iou > 0.93 and good.level == 1  # 長辺 1024 のレベル（500 以上で最も粗い）
        bad = check_alignment(slide, make_mask(base, (2048, 1536), shift=(0.3, 0.0)), mpp0=0.5, mask_mpp=1.0, params=params)
        assert bad.iou < 0.5
    finally:
        slide.close()


@pytest.mark.slow
def test_alignment_ignores_the_unprocessed_margin(tmp_path):
    # 幅 4500 → 完全なパッチは 4（1024 px × 4 = 4096），右の 404 px は未処理でマスクの右端 202 px は値 0．右の余白は画像では組織色にしておく
    base = synth_tissue_image(4500, 3072)
    arr = np.asarray(base).copy()
    arr[:, 4096:] = (225, 140, 185)
    base = Image.fromarray(arr, "RGB")
    levels = [base, base.resize((1125, 768), Image.LANCZOS), base.resize((281, 192), Image.LANCZOS)]
    path = tmp_path / "w.svs"
    path.write_bytes(build_tiled_svs(levels, mpp=0.5))
    slide = open_slide(path)
    try:
        size = (canvas_size(4500, 0.5, 1.0), canvas_size(3072, 0.5, 1.0))
        assert size == (2048 + 202, 1536)
        mask = Image.new("L", size, 0)  # 処理済みの領域（左 4096 px）だけにマスクを作り，右の余白は 0
        mask.paste(make_mask(base.crop((0, 0, 4096, 3072)), (2048, 1536)), (0, 0))
        res = check_alignment(slide, mask, mpp0=0.5, mask_mpp=1.0, params=AlignParams(min_side=500))
        assert res.exact is True and res.valid[0] < res.grid[0]  # 右の余白は比べない
        assert res.iou > 0.9
        nominal = check_alignment(slide, mask, mpp0=0.5, mask_mpp=1.0, params=AlignParams(min_side=500, geometry="nominal"))
        assert nominal.valid == nominal.grid and nominal.iou < res.iou - 0.05  # 余白まで比べると，組織色の余白が不一致になる
    finally:
        slide.close()


# --------------------------------------------------------------------------- 1 スライド


def selected_rows(tiles):
    """tiles: [(倍率コード，目標，x，y，side0)] → plan の selected 形式の表．"""
    rows = []
    for code, target, x, y, side0 in tiles:
        rows.append(
            {
                "magcode": code, "target_mpp": target, "x": x, "y": y, "side0": side0, "ix": 0, "iy": 0, "tissue_px": 90,
                "artifact_px": 5, "area_px": 100, "tissue_frac": 0.9, "artifact_frac": 0.05, "background_frac": 0.05,
            }
        )
    return pd.DataFrame(rows)


CODES = (("m025", 0.25), ("m050", 0.5), ("m100", 1.0), ("m200", 2.0))


def make_job(tmp_path, svs, mask_path, *, width, height, mpp0, mask_mpp, mask_size, sel, geometry="patch_grid", iou_min=0.5, slide_id="0a1b2c3d-1111-2222-3333-444455556666", align_kw=None, **kw):
    sel_path = tmp_path / "sel.parquet"
    sel.to_parquet(sel_path)
    return TileJob(
        slide_id=slide_id, slide_barcode="TCGA-XX-0000-01Z-00-DX1", batch=0, slide_path=str(svs), width=width, height=height, mpp0=mpp0,
        mask_path=str(mask_path), mask_mpp=mask_mpp, mask_size=mask_size, selected_path=str(sel_path), out_dir=str(tmp_path / "out" / slide_id),
        state_path=str(tmp_path / "state" / f"{slide_id}.json"), qc_thumb=str(tmp_path / "qc" / "t.jpg"), qc_classes=str(tmp_path / "qc" / "c.png"),
        misaligned_png=str(tmp_path / "mis" / "m.png"), tile=TileParams(**kw.get("tile", {})), align=AlignParams(iou_min=iou_min, min_side=500, geometry=geometry, **(align_kw or {})),
        codes=CODES,
    )


def test_tile_slide_writes_tar_parquet_and_marker(tmp_path):
    svs, base = write_svs(tmp_path, "s.svs", 4096, 3072, 0.5)
    mask_path = tmp_path / "mask.png"
    make_mask(base, (2048, 1536)).save(mask_path)
    sel = selected_rows(
        [("m050", 0.5, 1500, 1000, 392.0), ("m050", 0.5, 1000, 800, 392.0), ("m100", 1.0, 1200, 900, 784.0), ("m200", 2.0, 400, 300, 1568.0)]
    )
    job = make_job(tmp_path, svs, mask_path, width=4096, height=3072, mpp0=0.5, mask_mpp=1.0, mask_size=(2048, 1536), sel=sel)
    res = render.tile_slide(job)
    assert res["status"] == "tiled" and res["reason"] == "" and res["n_tiles"] == 4
    assert res["n_planned"] == {"m025": 0, "m050": 2, "m100": 1, "m200": 1} and res["n_written"] == res["n_planned"]
    assert res["align"]["iou"] > 0.9 and res["opened"]["width"] == 4096 and len(res["opened"]["levels"]) == 3
    assert res["levels_used"] == {"m050": 0, "m100": 0, "m200": 1}  # 0.5 µm のスライドでは，1.0 µm もレベル 0（レベル 1 は 2.0 µm）
    assert read_json(job.state_path)["status"] == "tiled"
    assert Path(job.qc_thumb).exists() and Path(job.qc_classes).exists()
    out = Path(job.out_dir)
    assert sorted(p.name for p in out.iterdir()) == ["m050.tar", "m100.tar", "m200.tar", "tiles.parquet"]
    df = pd.read_parquet(out / "tiles.parquet")
    assert list(df.columns) == list(render.TILE_COLUMNS) and len(df) == 4
    # (y, x) の順に書く
    assert df[df.magcode == "m050"][["x", "y"]].values.tolist() == [[1000, 800], [1500, 1000]]
    sid = job.slide_id
    assert df["key"].tolist()[0] == f"{sid}_m050_1000_800"
    for r in df.itertuples():
        raw = (out / r.tar).read_bytes()
        data = raw[r.offset : r.offset + r.jpeg_bytes]
        im = Image.open(io.BytesIO(data))
        assert im.size == (392, 392)
        with tarfile.open(out / r.tar) as tf:
            assert tf.extractfile(r.key + ".jpg").read() == data
    m200 = df[df.magcode == "m200"].iloc[0]
    assert m200.level == 1 and m200.level_mpp == pytest.approx(2.0) and m200.mpp0 == 0.5
    m100 = df[df.magcode == "m100"].iloc[0]
    assert m100.level == 0 and m100.level_mpp == pytest.approx(0.5)


def test_tile_content_is_the_requested_footprint(tmp_path):
    svs, base = write_svs(tmp_path, "s.svs", 4096, 3072, 0.5)
    mask_path = tmp_path / "mask.png"
    make_mask(base, (2048, 1536)).save(mask_path)
    # 組織の中心付近（ピンク）と，左上の角（背景の白）
    sel = selected_rows([("m050", 0.5, 2000, 1400, 392.0), ("m050", 0.5, 0, 0, 392.0)])
    job = make_job(tmp_path, svs, mask_path, width=4096, height=3072, mpp0=0.5, mask_mpp=1.0, mask_size=(2048, 1536), sel=sel)
    render.tile_slide(job)
    df = pd.read_parquet(Path(job.out_dir) / "tiles.parquet").sort_values(["y", "x"])
    tiles = []
    for r in df.itertuples():
        data = (Path(job.out_dir) / r.tar).read_bytes()[r.offset : r.offset + r.jpeg_bytes]
        tiles.append(np.asarray(Image.open(io.BytesIO(data))).reshape(-1, 3).mean(axis=0))
    white, pink = tiles
    assert white.min() > 245
    assert abs(pink[0] - 225) < 12 and abs(pink[1] - 140) < 12 and abs(pink[2] - 185) < 12


def test_tile_slide_excludes_a_misaligned_mask_and_leaves_no_output(tmp_path):
    svs, base = write_svs(tmp_path, "s.svs", 4096, 3072, 0.5)
    mask_path = tmp_path / "mask.png"
    make_mask(base, (2048, 1536), shift=(0.35, 0.2)).save(mask_path)
    sel = selected_rows([("m050", 0.5, 2000, 1400, 392.0)])
    job = make_job(tmp_path, svs, mask_path, width=4096, height=3072, mpp0=0.5, mask_mpp=1.0, mask_size=(2048, 1536), sel=sel)
    res = render.tile_slide(job)
    assert res["status"] == "excluded" and res["reason"] == render.MASK_MISALIGNED and res["align"]["iou"] < 0.5
    assert not Path(job.out_dir).exists()
    png = Path(job.misaligned_png)
    assert png.exists() and Image.open(png).size[0] > 800
    mark = read_json(job.state_path)
    assert mark["status"] == "excluded" and mark["reason"] == "mask_misaligned" and mark["n_tiles"] == 0
    assert Path(job.qc_thumb).exists()  # 位置合わせの確認用の図は除外したスライドにも残す


def test_the_iou_threshold_is_configurable(tmp_path):
    svs, base = write_svs(tmp_path, "s.svs", 4096, 3072, 0.5)
    mask_path = tmp_path / "mask.png"
    make_mask(base, (2048, 1536), shift=(0.35, 0.2)).save(mask_path)
    sel = selected_rows([("m050", 0.5, 2000, 1400, 392.0)])
    job = make_job(tmp_path, svs, mask_path, width=4096, height=3072, mpp0=0.5, mask_mpp=1.0, mask_size=(2048, 1536), sel=sel, iou_min=0.0)
    assert render.tile_slide(job)["status"] == "tiled"


def test_tile_slide_excludes_dimension_mismatch_open_failure_and_unreadable_mask(tmp_path):
    svs, base = write_svs(tmp_path, "s.svs", 4096, 3072, 0.5)
    mask_path = tmp_path / "mask.png"
    make_mask(base, (2048, 1536)).save(mask_path)
    sel = selected_rows([("m050", 0.5, 2000, 1400, 392.0)])
    common = dict(mpp0=0.5, mask_mpp=1.0, mask_size=(2048, 1536), sel=sel)
    res = render.tile_slide(make_job(tmp_path, svs, mask_path, width=4096, height=3000, **common))
    assert (res["status"], res["reason"]) == ("excluded", "dims_mismatch")
    junk = tmp_path / "junk.dcm"
    junk.write_bytes(b"not a slide" * 100)
    res = render.tile_slide(make_job(tmp_path, junk, mask_path, width=4096, height=3072, slide_id="aaaa", **common))
    assert (res["status"], res["reason"]) == ("excluded", "open_failed")
    bad_mask = tmp_path / "bad.png"
    bad_mask.write_bytes(b"\x89PNG broken")
    res = render.tile_slide(make_job(tmp_path, svs, bad_mask, width=4096, height=3072, slide_id="bbbb", **common))
    assert (res["status"], res["reason"]) == ("excluded", "mask_unreadable")
    res = render.tile_slide(make_job(tmp_path, svs, mask_path, width=4096, height=3072, slide_id="cccc", **{**common, "mask_size": (2000, 1536)}))
    assert (res["status"], res["reason"]) == ("excluded", "mask_unreadable") and "大きさ" in res["error"]


def test_a_stale_output_directory_is_replaced(tmp_path):
    svs, base = write_svs(tmp_path, "s.svs", 4096, 3072, 0.5)
    mask_path = tmp_path / "mask.png"
    make_mask(base, (2048, 1536)).save(mask_path)
    sel = selected_rows([("m050", 0.5, 2000, 1400, 392.0)])
    job = make_job(tmp_path, svs, mask_path, width=4096, height=3072, mpp0=0.5, mask_mpp=1.0, mask_size=(2048, 1536), sel=sel)
    out = Path(job.out_dir)
    out.mkdir(parents=True)
    (out / "m999.tar").write_bytes(b"left over from a crashed attempt")
    render.tile_slide(job)
    assert sorted(p.name for p in out.iterdir()) == ["m050.tar", "tiles.parquet"]


def test_tile_slide_reads_the_gdc_style_slide_with_twenty_five_micron_targets(tmp_path):
    # 0.25 µm/px のスライド（マスクは 1.5 µm/px，名目の倍率）．4 つの倍率すべてを読む
    svs, base = write_svs(tmp_path, "s.svs", 3000, 2000, 0.25)
    mask_path = tmp_path / "mask.png"
    make_mask(base, (500, 333)).save(mask_path)
    sel = selected_rows(
        [("m025", 0.25, 1000, 600, 392.0), ("m050", 0.5, 1000, 600, 784.0), ("m100", 1.0, 400, 200, 1568.0), ("m200", 2.0, 0, 0, 3136.0)]
    )
    job = make_job(tmp_path, svs, mask_path, width=3000, height=2000, mpp0=0.25, mask_mpp=1.5, mask_size=(500, 333), sel=sel, geometry="nominal")
    res = render.tile_slide(job)
    assert res["status"] == "tiled" and res["n_tiles"] == 4
    assert res["levels_used"] == {"m025": 0, "m050": 0, "m100": 1, "m200": 1}
    df = pd.read_parquet(Path(job.out_dir) / "tiles.parquet")
    assert dict(zip(df.magcode, df.level_mpp.round(3))) == {"m025": 0.25, "m050": 0.25, "m100": 1.0, "m200": 1.0}


# --------------------------------------------------------------------------- 色（YBR_ICT）と，ペンのインクがあるスライド


class FakeSlide:
    """numpy の画像を 1 レベルだけ持つスライド（OpenSlide の代わり）．``photometric`` は DICOM の PhotometricInterpretation．"""

    def __init__(self, image: Image.Image, photometric: str = "", ycc_encoded: bool = False):
        self.base = Image.merge("RGB", image.convert("YCbCr").split()) if ycc_encoded else image  # 成分を YCbCr のまま持つ（OpenSlide 4.0.1 の J2K YBR_ICT）
        w, h = image.size
        self.dimensions = (w, h)
        self.level_count = 2
        small = self.base.resize((w // 4, h // 4), Image.BOX)
        self._levels = [self.base, small]
        self.level_dimensions = [(w, h), small.size]
        self.level_downsamples = [1.0, w / small.size[0]]
        self.properties = {"dicom.PhotometricInterpretation": photometric} if photometric else {}

    def read_region(self, loc, level, size):
        img = Image.new("RGBA", size, (0, 0, 0, 0))
        ds = self.level_downsamples[level]
        x, y = int(loc[0] / ds), int(loc[1] / ds)
        crop = self._levels[level].crop((x, y, x + size[0], y + size[1])).convert("RGBA")
        img.paste(crop, (0, 0))
        return img

    def close(self):
        pass


def test_ycc_encoded_slide_gets_correct_colours_only_when_the_photometric_says_so():
    base = synth_tissue_image(800, 600)
    wrong = FakeSlide(base, photometric="YBR_ICT", ycc_encoded=True)
    ok = FakeSlide(base, photometric="RGB")
    for slide, ycc in ((wrong, True), (ok, False)):
        img, _, _, _ = read_overview(slide, 1, 4096, ycc=ycc)
        assert background_spread(img) < 5
        assert abs(np.asarray(img)[img.size[1] // 2, img.size[0] // 2].astype(int) - np.array([225, 140, 185])).max() < 40
    # 変換しないとピンクがかった背景になる
    raw, _, _, _ = read_overview(wrong, 1, 4096, ycc=False)
    assert background_spread(raw) > 100
    assert render._Reader.__init__ is not None


def make_fake_job(tmp_path, slide, mask, *, iou_min=0.5, align_kw=None):
    mask_path = tmp_path / "mask.png"
    mask.save(mask_path)
    sel = selected_rows([("m050", 0.5, 400, 300, 392.0)])
    return make_job(tmp_path, "fake.svs", mask_path, width=slide.dimensions[0], height=slide.dimensions[1], mpp0=0.5, mask_mpp=1.0,
                    mask_size=mask.size, sel=sel, geometry="nominal", iou_min=iou_min, align_kw=align_kw)


def test_tile_slide_converts_ycc_slides_and_records_it(tmp_path, monkeypatch):
    base = synth_tissue_image(2048, 1536)
    slide = FakeSlide(base, photometric="YBR_ICT", ycc_encoded=True)
    monkeypatch.setattr(render, "open_slide", lambda path: slide)
    job = make_fake_job(tmp_path, slide, make_mask(base, (1024, 768)))
    res = render.tile_slide(job)
    assert res["status"] == "tiled" and res["color"] == {"photometric": "YBR_ICT", "ycc_converted": True}
    assert res["align"]["bg_spread"] < 5
    df = pd.read_parquet(Path(job.out_dir) / "tiles.parquet")
    r = df.iloc[0]
    data = (Path(job.out_dir) / r.tar).read_bytes()[r.offset : r.offset + r.jpeg_bytes]
    tile = np.asarray(Image.open(io.BytesIO(data))).reshape(-1, 3).mean(axis=0)
    ref = np.asarray(base.crop((400, 300, 792, 692))).reshape(-1, 3).mean(axis=0)
    assert np.abs(tile - ref).max() < 6  # 色が正しい（変換しなければ 50 以上ずれる）


def test_a_colour_cast_that_is_not_explained_by_the_photometric_is_excluded(tmp_path, monkeypatch):
    base = synth_tissue_image(2048, 1536)
    slide = FakeSlide(base, photometric="RGB", ycc_encoded=True)  # 成分が YCbCr なのに RGB と名乗る（想定外の組み合わせ）
    monkeypatch.setattr(render, "open_slide", lambda path: slide)
    job = make_fake_job(tmp_path, slide, make_mask(base, (1024, 768)))
    res = render.tile_slide(job)
    assert (res["status"], res["reason"]) == ("excluded", "color_check_failed") and not Path(job.out_dir).exists()
    # 逆に，変換が要らないスライドを変換してしまっても検出できる（背景がマゼンタになり，R-G の相関も崩れる）
    slide = FakeSlide(base, photometric="YBR_ICT", ycc_encoded=False)
    monkeypatch.setattr(render, "open_slide", lambda path: slide)
    sub = tmp_path / "b"
    sub.mkdir()
    res = render.tile_slide(make_fake_job(sub, slide, make_mask(base, (1024, 768))))
    assert res["reason"] == "color_check_failed" and "不自然" in res["error"]


def test_unsupported_photometric_is_excluded(tmp_path, monkeypatch):
    base = synth_tissue_image(2048, 1536)
    slide = FakeSlide(base, photometric="YBR_RCT")
    monkeypatch.setattr(render, "open_slide", lambda path: slide)
    res = render.tile_slide(make_fake_job(tmp_path, slide, make_mask(base, (1024, 768))))
    assert (res["status"], res["reason"]) == ("excluded", "unsupported_color")


def test_pen_ink_does_not_cause_a_false_misalignment(tmp_path, monkeypatch):
    # 組織（ピンク）のまわりに，青いインクの輪．マスクは組織だけを覆う（輪は背景）
    base = synth_tissue_image(2048, 1536)
    arr = np.asarray(base).copy()
    yy, xx = np.mgrid[0:1536, 0:2048]
    r = np.sqrt(((xx - 1024) / 1000.0) ** 2 + ((yy - 768) / 740.0) ** 2)
    ring = (r > 0.80) & (r < 0.97)
    arr[ring] = (90, 130, 215)
    img = Image.fromarray(arr, "RGB")
    slide = FakeSlide(img, photometric="RGB")
    monkeypatch.setattr(render, "open_slide", lambda path: slide)
    mask = make_mask(base, (1024, 768))  # 組織だけ（インクの輪は含まない）
    res = render.tile_slide(make_fake_job(tmp_path, slide, mask))
    assert res["status"] == "tiled"
    assert res["align"]["iou_sat"] < 0.7 and res["align"]["iou_hue"] > 0.95 and res["align"]["iou"] == max(res["align"]["iou_hue"], res["align"]["iou_loose"])
    assert res["align"]["variant"] in ("hue", "loose") and res["align"]["iou_nopen"] is None  # 基準を超えたので，ペンを除くマスクは求めない
    # ずれたマスクは，色相で絞っても IoU が低いので除外される
    shifted = make_mask(base, (1024, 768), shift=(0.3, 0.15))
    sub = tmp_path / "s"
    sub.mkdir()
    res = render.tile_slide(make_fake_job(sub, slide, shifted))
    assert res["reason"] == "mask_misaligned" and res["align"]["iou"] < 0.5


def test_the_literal_saturation_rule_can_be_selected(tmp_path, monkeypatch):
    """既定の判定は 3 通りの最大．``variants: [sat]`` にすると，彩度の大津の二値化だけで判定する（ほかの値も記録は残る）．"""
    base = synth_tissue_image(2048, 1536)
    arr = np.asarray(base).copy()
    yy, xx = np.mgrid[0:1536, 0:2048]
    r = np.sqrt(((xx - 1024) / 1000.0) ** 2 + ((yy - 768) / 740.0) ** 2)
    arr[(r > 0.80) & (r < 0.97)] = (90, 130, 215)  # 青いインクの輪
    slide = FakeSlide(Image.fromarray(arr, "RGB"), photometric="RGB")
    monkeypatch.setattr(render, "open_slide", lambda path: slide)
    mask = make_mask(base, (1024, 768))
    res = render.tile_slide(make_fake_job(tmp_path, slide, mask, iou_min=0.8))
    assert res["status"] == "tiled" and res["align"]["variant"] in ("hue", "loose") and res["align"]["iou"] > 0.95
    sub = tmp_path / "literal"
    sub.mkdir()
    res = render.tile_slide(make_fake_job(sub, slide, mask, iou_min=0.8, align_kw={"variants": ("sat",), "pen_free": False}))
    assert (res["status"], res["reason"]) == ("excluded", "mask_misaligned")
    a = res["align"]
    assert a["variant"] == "sat" and a["iou"] == a["iou_sat"] < 0.8 and a["iou_hue"] > 0.95 and a["iou_nopen"] is None  # 判定に使わなかった値も残る


def test_the_pen_free_comparison_can_be_switched_off(tmp_path):
    base = synth_tissue_image(2048, 1536)
    slide = FakeSlide(base, photometric="RGB")
    arr = np.asarray(make_mask(base, (1024, 768))).copy()
    arr[arr != TISSUE] = PEN  # 組織のまわり全部を，マスクがペンとして覆っている（組織は画面の 4 割弱）
    mask = Image.fromarray(arr, "L")
    kw = dict(mpp0=0.5, mask_mpp=1.0)
    on = check_alignment(slide, mask, params=AlignParams(min_side=500, geometry="nominal"), **kw)
    off = check_alignment(slide, mask, params=AlignParams(min_side=500, geometry="nominal", pen_free=False), **kw)
    assert on.iou > 0.9 and on.variant.endswith("/nopen") and on.iou_nopen is not None and on.iou_nopen > 0.9
    assert off.iou < 0.5 and off.iou_nopen is None and off.variant in ("sat", "hue", "loose")


def test_a_mask_that_covers_only_part_of_the_tissue_is_aligned_but_has_a_low_iou(tmp_path, monkeypatch):
    base = synth_tissue_image(2048, 1536)
    slide = FakeSlide(base, photometric="RGB")
    monkeypatch.setattr(render, "open_slide", lambda path: slide)
    full = np.asarray(make_mask(base, (1024, 768))).copy()
    partial = full.copy()
    partial[:, :512] = BACKGROUND  # 組織の左半分をマスクが取りこぼしている（位置は合っている）
    partial[:300] = BACKGROUND
    mask = Image.fromarray(partial, "L")
    # 既定（IoU だけで判定）では除外される．precision と recall は記録される
    res = render.tile_slide(make_fake_job(tmp_path, slide, mask))
    assert (res["status"], res["reason"]) == ("excluded", "mask_misaligned")
    assert res["align"]["iou"] < 0.5 and res["align"]["precision"] > 0.95 and res["align"]["recall"] < 0.5
    # mask_precision_min を設定すると，位置が合っているので通す
    sub = tmp_path / "p"
    sub.mkdir()
    res = render.tile_slide(make_fake_job(sub, slide, mask, align_kw={"precision_min": 0.85}))
    assert res["status"] == "tiled" and res["align"]["iou"] < 0.5
    # ずれたマスクは precision も低いので，設定しても除外される
    sub2 = tmp_path / "q"
    sub2.mkdir()
    shifted = make_mask(base, (1024, 768), shift=(0.45, 0.4))
    res = render.tile_slide(make_fake_job(sub2, slide, shifted, align_kw={"precision_min": 0.85}))
    assert res["reason"] == "mask_misaligned" and res["align"]["precision"] < 0.85


def test_an_empty_mask_is_reported_as_empty_not_misaligned(tmp_path, monkeypatch):
    base = synth_tissue_image(2048, 1536)
    slide = FakeSlide(base, photometric="RGB")
    monkeypatch.setattr(render, "open_slide", lambda path: slide)
    empty = Image.fromarray(np.full((768, 1024), BACKGROUND, np.uint8), "L")
    res = render.tile_slide(make_fake_job(tmp_path, slide, empty, align_kw={"precision_min": 0.0}))
    assert (res["status"], res["reason"]) == ("excluded", "mask_empty") and Path(make_fake_job(tmp_path, slide, empty).misaligned_png).exists()


# --------------------------------------------------------------------------- recall の規則


def old_decision_is_misaligned(p: AlignParams, iou: float, precision: float, mask_frac: float) -> bool:
    """recall の規則を足す前の判定（``_process`` の IoU・precision の条件）．"""
    if iou >= p.iou_min:
        return False
    return not (p.precision_min is not None and precision >= p.precision_min and mask_frac >= p.min_mask_frac)


RECALL_ON = dict(recall_min=0.95, recall_precision_floor=0.03, recall_max_mask_frac=0.80)


@pytest.mark.parametrize(
    "kw, iou, precision, recall, mask_frac, expected",
    [
        ({}, 0.60, 0.60, 0.99, 0.40, "iou"),  # IoU が基準以上
        ({}, 0.50, 0.50, 0.50, 0.40, "iou"),  # 基準ちょうどは通す
        ({}, 0.4999, 0.5, 0.99, 0.40, ""),
        ({**RECALL_ON}, 0.60, 0.60, 0.99, 0.40, "iou"),  # recall も満たすが，先の規則を記録する
        ({"precision_min": 0.85}, 0.20, 0.90, 0.20, 0.30, "precision"),  # precision の規則
        ({"precision_min": 0.85}, 0.20, 0.85, 0.20, 0.30, "precision"),
        ({"precision_min": 0.85}, 0.20, 0.8499, 0.20, 0.30, ""),
        ({"precision_min": 0.85}, 0.20, 0.99, 0.20, 0.005, ""),  # マスクが小さすぎる（min_mask_frac 未満）と precision では通さない
        ({"precision_min": 0.85, **RECALL_ON}, 0.20, 0.90, 0.99, 0.30, "precision"),  # precision も recall も満たすなら precision
        ({**RECALL_ON}, 0.20, 0.20, 0.97, 0.40, "recall"),  # recall の規則
        ({**RECALL_ON}, 0.20, 0.20, 0.95, 0.40, "recall"),  # recall ちょうど
        ({**RECALL_ON}, 0.20, 0.20, 0.9499, 0.40, ""),
        ({**RECALL_ON}, 0.20, 0.03, 0.99, 0.40, "recall"),  # precision の下限ちょうど
        ({**RECALL_ON}, 0.02, 0.0299, 0.99, 0.40, ""),  # precision が下限未満: マスクの大半が画像の組織に載っていない
        ({**RECALL_ON}, 0.10, 0.10, 1.0, 0.80, "recall"),  # マスクの割合の上限ちょうど
        ({**RECALL_ON}, 0.10, 0.10, 1.0, 0.8001, ""),  # マスクが範囲の大半を非背景にしている
        ({**RECALL_ON}, 0.39, 0.39, 0.999, 0.76, "recall"),  # マスクが範囲の 4 分の 3 を超えて非背景にしていても，上限以下なら通す（大きな検体が視野を埋めるスライド）
        ({**RECALL_ON}, 0.10, 0.10, 1.0, 1.0, ""),  # 全部が非背景
        ({**RECALL_ON}, 0.01, 0.03, 0.02, 0.30, ""),  # 別のスライドのマスク（画像の組織を覆っていない）
        ({**RECALL_ON, "recall_precision_floor": 0.5}, 0.20, 0.20, 0.99, 0.40, ""),  # 設定で下限を変える
        ({**RECALL_ON, "recall_max_mask_frac": 0.3}, 0.20, 0.20, 0.99, 0.40, ""),
        ({"recall_min": None, "recall_precision_floor": 0.0, "recall_max_mask_frac": 1.0}, 0.20, 0.20, 1.0, 0.40, ""),  # 規則が無効なら，ほかの 2 つの値は効かない
    ],
)
def test_align_rule_branches(kw, iou, precision, recall, mask_frac, expected):
    assert align_rule(AlignParams(**kw), iou=iou, precision=precision, recall=recall, mask_frac=mask_frac) == expected


def test_align_rule_without_the_recall_rule_is_the_decision_it_replaced():
    """``recall_min: null`` なら，recall・precision の下限・マスクの割合の上限に依らず，これまでの判定（IoU と precision）と同じ．"""
    values = (0.0, 0.2, 0.4999, 0.5, 0.8, 0.85, 1.0)
    fracs = (0.0, 0.005, 0.01, 0.4, 0.76, 0.81, 1.0)
    n = 0
    for iou_min in (0.5, 0.8):
        for precision_min in (None, 0.5, 0.85):
            for floor, cap in ((0.03, 0.80), (0.0, 1.0), (1.0, 0.01)):
                p = AlignParams(iou_min=iou_min, precision_min=precision_min, recall_min=None, recall_precision_floor=floor, recall_max_mask_frac=cap)
                for iou in values:
                    for precision in values:
                        for recall in (0.0, 0.96, 1.0):
                            for mask_frac in fracs:
                                rule = align_rule(p, iou=iou, precision=precision, recall=recall, mask_frac=mask_frac)
                                assert (rule == "") == old_decision_is_misaligned(p, iou, precision, mask_frac), (p, iou, precision, recall, mask_frac)
                                assert rule in ("", "iou", "precision")
                                n += 1
    assert n > 5000
    # 規則を足しても，通すものが減ることはない（IoU・precision で通したものは，recall の規則を有効にしても同じ規則で通る）
    on = AlignParams(precision_min=0.85, **RECALL_ON)
    off = AlignParams(precision_min=0.85)
    for iou in values:
        for precision in values:
            for recall in (0.0, 0.96, 1.0):
                for mask_frac in fracs:
                    a = align_rule(off, iou=iou, precision=precision, recall=recall, mask_frac=mask_frac)
                    b = align_rule(on, iou=iou, precision=precision, recall=recall, mask_frac=mask_frac)
                    assert b == a or (a == "" and b == "recall")


def test_recall_shortfalls_name_the_unmet_conditions():
    p = AlignParams(**RECALL_ON)
    assert recall_shortfalls(AlignParams(), precision=0.0, recall=0.0, mask_frac=1.0) == []  # 無効なら何も言わない
    assert recall_shortfalls(p, precision=0.2, recall=0.99, mask_frac=0.4) == []
    assert recall_shortfalls(p, precision=0.2, recall=0.5, mask_frac=0.4) == ["recall 0.500 < 0.95"]
    assert recall_shortfalls(p, precision=0.01, recall=0.99, mask_frac=0.9) == ["precision 0.010 < 0.03", "マスクの非背景 0.900 > 0.8"]


def test_align_params_of_recipe_restores_the_settings_that_the_recipe_recorded():
    for params in (AlignParams(precision_min=0.85), AlignParams(precision_min=0.85, **RECALL_ON), AlignParams(variants=("sat",), pen_free=False, iou_min=0.6)):
        assert align_params_of_recipe(render.recipe_of(TileParams(), params)["align"]) == params
    # recall の規則の項目がない recipe（規則を足す前に作った印）は，規則が無効の設定になる．知らない項目は無視する
    legacy = {"iou_min": 0.5, "precision_min": 0.85, "variants": ["sat", "hue", "loose"], "pen_free": True, "from_a_later_version": 1}
    assert align_params_of_recipe(legacy) == AlignParams(precision_min=0.85)
    assert align_params_of_recipe({"variants": None}) is None


def test_mark_align_rule_reads_the_recorded_rule_and_derives_it_for_a_mark_made_before_rules_were_recorded():
    recipe = render.recipe_of(TileParams(), AlignParams(precision_min=0.85))

    def mark(status="tiled", recipe=recipe, **align):
        out = {"status": status, "align": {"iou": 0.9, "precision": 0.95, "recall": 0.99, "mask_frac": 0.5, **align}}
        if recipe is not None:
            out["recipe"] = recipe
        return out

    assert mark_align_rule(mark(rule="recall")) == "recall"  # 記録した規則を使う
    assert mark_align_rule(mark(rule="precision", iou=0.9)) == "precision"
    # 規則を記録する前の印は，印の recipe の設定と指標から，そのとき通した規則を求める
    assert mark_align_rule(mark()) == "iou"
    assert mark_align_rule(mark(iou=0.2)) == "precision"
    assert mark_align_rule(mark(iou=0.2, mask_frac=0.005)) == ""  # 求めた結果が通らないなら，空（丸めた指標の境界など）
    # タイル化していないスライド，recipe か指標がない印は空
    assert mark_align_rule(mark(status="excluded")) == ""
    assert mark_align_rule(mark(recipe=None)) == ""
    assert mark_align_rule({"status": "tiled", "recipe": recipe}) == ""
    assert mark_align_rule(mark(precision=None)) == ""
    assert mark_align_rule(mark(precision="x")) == ""
    # recipe が recall の規則を有効にしていれば，その設定で求める．無効の recipe では，同じ指標でも通らない
    on = render.recipe_of(TileParams(), AlignParams(precision_min=0.85, **RECALL_ON))
    assert mark_align_rule(mark(recipe=on, iou=0.2, precision=0.2, recall=0.99, mask_frac=0.4)) == "recall"
    assert mark_align_rule(mark(iou=0.2, precision=0.2, recall=0.99, mask_frac=0.4)) == ""


def test_the_recipe_leaves_out_the_recall_rule_while_it_is_off():
    """規則が無効なら，recipe（と ``recipe_sha256``）は，規則を足す前のものと同じ．有効にすると 3 項目が載り，recipe が変わる．"""
    legacy_align = {
        "iou_min": 0.5, "min_side": 1000, "max_side": 4096, "thumb_side": 800, "geometry": "patch_grid", "max_bg_spread": 80, "precision_min": 0.85,
        "min_mask_frac": 0.01, "empty_mask_frac": 0.001, "variants": ["sat", "hue", "loose"], "pen_free": True,
    }
    legacy_tile = {"size": 392, "quality": 90, "subsampling": "4:2:0", "level_slack": 1.0, "max_failed_frac": 0.02}
    off = render.recipe_of(TileParams(), AlignParams(precision_min=0.85))
    assert off == {"tile": legacy_tile, "align": legacy_align}
    assert render.recipe_sha256(off) == render.recipe_sha256({"tile": legacy_tile, "align": legacy_align})
    # 無効のときは，ほかの 2 項目を変えても recipe は変わらない（判定に効かない）
    assert render.recipe_of(TileParams(), AlignParams(precision_min=0.85, recall_precision_floor=0.2, recall_max_mask_frac=0.5)) == off
    on = render.recipe_of(TileParams(), AlignParams(precision_min=0.85, **RECALL_ON))
    assert on["align"] == {**legacy_align, **RECALL_ON} and render.recipe_sha256(on) != render.recipe_sha256(off)
    assert set(render.RECALL_RECIPE_KEYS) == set(RECALL_ON)


def pale_slide(radius=0.18):
    """画像の組織（彩度の検出）が小さい（面積の約 1 割）スライドと，標準の大きさの組織を覆うマスクの元の画像．"""
    image = synth_tissue_image(2048, 1536, radius=radius)
    wide = synth_tissue_image(2048, 1536, radius=0.35)
    return FakeSlide(image, photometric="RGB"), wide


def run_fake(tmp_path, name, slide, mask, **align_kw):
    sub = tmp_path / name
    sub.mkdir()
    return render.tile_slide(make_fake_job(sub, slide, mask, align_kw=align_kw))


def test_the_recall_rule_accepts_a_mask_that_covers_all_of_a_thinly_detected_tissue(tmp_path, monkeypatch):
    slide, wide = pale_slide()
    monkeypatch.setattr(render, "open_slide", lambda path: slide)
    mask = make_mask(wide, (1024, 768))  # 組織の検出より広く，その全部を覆う
    # 既定（規則が無効）では，IoU が低いので除外される．指標は残る
    off = run_fake(tmp_path, "off", slide, mask)
    a = off["align"]
    assert (off["status"], off["reason"]) == ("excluded", "mask_misaligned") and a["rule"] == ""
    assert a["iou"] < 0.4 and a["precision"] < 0.4 and a["recall"] > 0.99 and 0.3 < a["mask_frac"] < 0.5 and a["img_frac"] < 0.15
    assert "recall の規則" not in off["error"]  # 無効なら，メッセージはこれまでと同じ
    assert off["error"].endswith("IoU < 0.5")
    # 規則を有効にすると通り，通した規則が印に残る．指標はそのまま
    on = run_fake(tmp_path, "on", slide, mask, **RECALL_ON)
    assert on["status"] == "tiled" and on["align"]["rule"] == "recall" and on["align"]["iou"] < 0.4 and on["n_tiles"] == 1
    for key in ("iou", "iou_sat", "iou_hue", "iou_loose", "precision", "recall", "img_frac", "mask_frac"):
        assert on["align"][key] == a[key], key
    assert read_json(tmp_path / "on" / "state" / "0a1b2c3d-1111-2222-3333-444455556666.json")["align"]["rule"] == "recall"
    # recall の規則を有効にしても，IoU で通るスライドは iou のまま
    ok = FakeSlide(synth_tissue_image(2048, 1536), photometric="RGB")
    monkeypatch.setattr(render, "open_slide", lambda path: ok)
    res = run_fake(tmp_path, "iou", ok, make_mask(wide, (1024, 768)), **RECALL_ON)
    assert res["status"] == "tiled" and res["align"]["rule"] == "iou"


def test_the_recall_rule_rejects_a_shifted_mask_an_everything_mask_and_unmet_floors(tmp_path, monkeypatch):
    slide, wide = pale_slide()
    monkeypatch.setattr(render, "open_slide", lambda path: slide)
    # 大きくずれたマスク（別のスライドのマスクに当たる）: 画像の組織を覆わないので recall が低い
    wrong = run_fake(tmp_path, "wrong", slide, make_mask(wide, (1024, 768), shift=(0.45, 0.4)), **RECALL_ON)
    assert (wrong["status"], wrong["reason"]) == ("excluded", "mask_misaligned") and wrong["align"]["rule"] == "" and wrong["align"]["recall"] < 0.5
    assert "recall の規則を満たさない（recall " in wrong["error"] and "< 0.95" in wrong["error"]
    # 全部が組織のマスク: recall は 1 だが，検査の範囲を埋めている
    everything = Image.fromarray(np.full((768, 1024), TISSUE, np.uint8), "L")
    full = run_fake(tmp_path, "full", slide, everything, **RECALL_ON)
    assert (full["status"], full["reason"]) == ("excluded", "mask_misaligned") and full["align"]["recall"] > 0.99 and full["align"]["mask_frac"] == 1.0
    assert full["align"]["precision"] > 0.03 and "マスクの非背景 1.000 > 0.8" in full["error"]
    # 全部が非背景でも，上限を 1 にすれば通る（上限だけが理由）
    assert run_fake(tmp_path, "full1", slide, everything, **{**RECALL_ON, "recall_max_mask_frac": 1.0})["align"]["rule"] == "recall"
    # マスクの割合の上限・precision の下限を厳しくすると，通っていたものが除外される．理由に，満たしていない条件が出る
    mask = make_mask(wide, (1024, 768))
    capped = run_fake(tmp_path, "cap", slide, mask, **{**RECALL_ON, "recall_max_mask_frac": 0.3})
    assert capped["reason"] == "mask_misaligned" and "マスクの非背景 0.3" in capped["error"] and "> 0.3" in capped["error"] and "recall 0." not in capped["error"]
    floored = run_fake(tmp_path, "floor", slide, mask, **{**RECALL_ON, "recall_precision_floor": 0.9})
    assert floored["reason"] == "mask_misaligned" and "precision 0." in floored["error"] and "< 0.9" in floored["error"]
    assert (tmp_path / "cap" / "mis" / "m.png").exists() and (tmp_path / "wrong" / "mis" / "m.png").exists()  # 除外したスライドには確認図を残す
    assert not (tmp_path / "full1" / "mis" / "m.png").exists()  # 通したスライドには作らない


def test_the_recall_rule_only_checks_that_the_mask_covers_the_detected_tissue(tmp_path, monkeypatch):
    """画像の組織が小さく，マスクがそれより広ければ，少しずれたマスクも通る（README に書いた，この規則の限界）．大きくずれたマスクは通らない．"""
    slide, wide = pale_slide()
    monkeypatch.setattr(render, "open_slide", lambda path: slide)
    near = run_fake(tmp_path, "near", slide, make_mask(wide, (1024, 768), shift=(0.05, 0.04)), **RECALL_ON)
    assert near["status"] == "tiled" and near["align"]["rule"] == "recall" and near["align"]["recall"] >= 0.95 and near["align"]["iou"] < 0.5
    far = run_fake(tmp_path, "far", slide, make_mask(wide, (1024, 768), shift=(0.2, 0.2)), **RECALL_ON)
    assert (far["status"], far["reason"]) == ("excluded", "mask_misaligned") and far["align"]["recall"] < 0.95


def test_a_slide_that_fails_an_earlier_check_keeps_its_exclusion_reason_under_the_recall_rule(tmp_path, monkeypatch):
    slide, wide = pale_slide()
    monkeypatch.setattr(render, "open_slide", lambda path: slide)
    empty = Image.fromarray(np.full((768, 1024), BACKGROUND, np.uint8), "L")
    res = run_fake(tmp_path, "empty", slide, empty, **RECALL_ON)
    assert (res["status"], res["reason"]) == ("excluded", "mask_empty") and res["align"]["rule"] == ""


# --------------------------------------------------------------------------- 読めない領域（JP2 形式の端のタイルなど）


class BrokenRegionSlide(FakeSlide):
    """指定した矩形（レベル 0 の座標）に触れる読み出しが失敗するスライド．失敗したハンドルは以後すべて失敗する（OpenSlide と同じ）．"""

    def __init__(self, image, bad_rect, **kw):
        super().__init__(image, **kw)
        self.bad_rect = bad_rect
        self.dead = False
        self.opened = 1

    def __getattribute__(self, name):
        # OpenSlide の，エラー後のハンドルは属性の参照（level_count など）も失敗する
        if name in ("dimensions", "level_count", "level_dimensions", "level_downsamples", "properties") and object.__getattribute__(self, "__dict__").get("dead"):
            raise RuntimeError("handle is in an error state")
        return object.__getattribute__(self, name)

    def read_region(self, loc, level, size):
        if self.dead:
            raise RuntimeError("handle is in an error state")
        ds = self.level_downsamples[level]
        x0, y0, x1, y1 = loc[0], loc[1], loc[0] + size[0] * ds, loc[1] + size[1] * ds
        bx0, by0, bx1, by1 = self.bad_rect
        if x0 < bx1 and x1 > bx0 and y0 < by1 and y1 > by0:
            self.dead = True
            raise RuntimeError("OpenJPEG error: Expected a SOC marker")
        return super().read_region(loc, level, size)


def test_slide_handle_reopens_after_an_error_before_the_next_read():
    base = synth_tissue_image(800, 600)
    opened = []

    def opener():
        s = BrokenRegionSlide(base, (0, 500, 800, 600))
        opened.append(s)
        return s

    h = SlideHandle(opener)
    assert h.dimensions == (800, 600) and len(opened) == 1
    h.read_region((0, 0), 0, (100, 100))
    with pytest.raises(RuntimeError):
        h.read_region((0, 520), 0, (50, 50))  # 壊れた所
    assert opened[0].dead and len(opened) == 1
    h.read_region((0, 0), 0, (100, 100))  # 次の読み出しの前に開き直すので，健全な所は読める
    assert len(opened) == 2 and not opened[1].dead


def test_overview_survives_unreadable_blocks_and_fills_them_with_white():
    base = synth_tissue_image(1024, 1024)
    handle = SlideHandle(lambda: BrokenRegionSlide(base, (0, 900, 1024, 1024)))  # 下端が読めない
    img, sx, sy, bad = read_overview(handle, 0, 4096)
    assert img.size == (1024, 1024) and bad >= 4 and sx == 1.0
    arr = np.asarray(img)
    assert arr[950:, :].min() > 250  # 読めなかった所は白
    assert np.abs(arr[:600].astype(int) - np.asarray(base)[:600].astype(int)).max() == 0  # 読めた所はそのまま
    # 帯ごとの読み出し（縮小）でも同じ
    handle2 = SlideHandle(lambda: BrokenRegionSlide(base, (0, 900, 1024, 1024)))
    small, _, _, bad2 = read_overview(handle2, 0, 512)
    assert small.size == (512, 512) and bad2 >= 1


def test_tile_slide_survives_a_few_unreadable_tiles_but_not_many(tmp_path, monkeypatch):
    base = synth_tissue_image(2048, 1536)
    holder = {}

    def opener(path):
        return BrokenRegionSlide(base, holder["bad"])

    monkeypatch.setattr(render, "open_slide", opener)
    mask = make_mask(base, (1024, 768))
    # 選んだ 12 枚のうち，1 枚（x = 400，y = 300）だけが読めない領域に触れる → 除外しない（許容は 3 枚まで）
    tiles = [("m050", 0.5, 400 + 392 * i, 300 + 392 * j, 392.0) for i in range(2) for j in range(2)]
    holder["bad"] = (390, 290, 420, 330)
    job = make_job(tmp_path, "fake.svs", _save(mask, tmp_path), width=2048, height=1536, mpp0=0.5, mask_mpp=1.0, mask_size=mask.size,
                   sel=selected_rows(tiles), geometry="nominal")
    res = render.tile_slide(job)
    assert res["status"] == "tiled" and res["n_planned"]["m050"] == 4 and res["n_written"]["m050"] == 3 and res["n_failed"]["m050"] == 1
    df = pd.read_parquet(Path(job.out_dir) / "tiles.parquet")
    assert len(df) == 3 and (df["x"] == 400).sum() == 1  # (400, 300) の 1 枚が抜けている
    # 全部が読めない領域に触れるなら，許容（3 枚）を超えるので除外する
    holder["bad"] = (0, 0, 2048, 1536)
    sub = tmp_path / "many"
    sub.mkdir()
    many = [("m050", 0.5, 100 + 392 * i, 100 + 392 * j, 392.0) for i in range(3) for j in range(2)]
    job2 = make_job(sub, "fake.svs", _save(mask, sub), width=2048, height=1536, mpp0=0.5, mask_mpp=1.0, mask_size=mask.size, sel=selected_rows(many), geometry="nominal")
    res2 = render.tile_slide(job2)
    assert res2["status"] == "excluded" and res2["reason"] in ("tile_failed", "mask_misaligned", "color_check_failed", "mask_empty")


def _save(mask, tmp_path):
    p = tmp_path / "mask.png"
    mask.save(p)
    return p
