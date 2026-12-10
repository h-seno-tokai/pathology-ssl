import pytest

from pathssl.data.masks import geometry
from pathssl.data.masks.geometry import MODEL_PATCH, mask_geometry

# 実際の TCGA の診断スライドの (レベル 0 の幅, 高さ, MPP, マスクの MPP) と，配布されているマスクの (幅, 高さ)
REAL = [
    (101184, 74432, 0.25, 1.5, 16864, 12405),
    (133456, 88787, 0.2505, 1.5, 22293, 14831),
    (48002, 35558, 0.5015, 1.0, 24095, 17848),
    (84003, 41628, 0.5015, 1.0, 42166, 20895),
    (74024, 41741, 0.4993, 1.0, 36975, 20849),
    (109559, 83483, 0.2527, 1.5, 18458, 14064),
    (123503, 83308, 0.2527, 1.0, 31210, 21053),
    (46336, 44288, 0.2325, 1.5, 7182, 6865),
    (107576, 76286, 0.2456, 1.5, 17613, 12490),
]


def test_patch_size_truncates():
    assert geometry.patch_size_l0(0.5015, 1.0) == 1020  # 1020.94 を切り捨て
    assert geometry.patch_size_l0(0.25, 1.5) == 3072
    assert geometry.patch_size_l0(0.5, 1.5) == 1536


@pytest.mark.parametrize("w, h, mpp, mask_mpp, mw, mh", REAL)
def test_canvas_size_reproduces_real_masks(w, h, mpp, mask_mpp, mw, mh):
    assert (geometry.canvas_size(w, mpp, mask_mpp), geometry.canvas_size(h, mpp, mask_mpp)) == (mw, mh)


@pytest.mark.parametrize("w, h, mpp, mask_mpp, mw, mh", REAL)
def test_geometry_of_real_masks_is_exact_and_uses_the_patch_grid(w, h, mpp, mask_mpp, mw, mh):
    g = mask_geometry(w, h, mpp, mask_mpp, actual_size=(mw, mh))
    p = geometry.patch_size_l0(mpp, mask_mpp)
    assert g.exact is True and g.mode == "patch_grid" and g.patch_l0 == p
    assert g.scale == MODEL_PATCH / p
    assert (g.canvas_w, g.canvas_h) == (mw, mh)
    assert (g.valid_w, g.valid_h) == (w // p * MODEL_PATCH, h // p * MODEL_PATCH)
    assert g.valid_w <= mw and g.valid_h <= mh
    # 倍率は名目より大きく，その差は p の切り捨てのぶん（1/p 未満）
    nominal = mpp / mask_mpp
    assert nominal <= g.scale < nominal * (1 + 1 / p) * (1 + 1e-12)


def test_patch_grid_scale_differs_from_nominal_by_the_truncation():
    g = mask_geometry(84003, 41628, 0.5015, 1.0, actual_size=(42166, 20895))
    assert g.scale == pytest.approx(512 / 1020)
    assert g.scale / (0.5015 / 1.0) == pytest.approx(1.00092, abs=1e-5)
    # 右端（レベル 0 の x = 83640 = 82 パッチ）はマスクの 41984 px．名目の倍率では 41944 px とずれる
    assert g.to_mask(83640) == pytest.approx(41984)
    assert 83640 * 0.5015 == pytest.approx(41945.5, abs=0.1)
    assert g.to_level0(41984) == pytest.approx(83640)


def test_unexpected_mask_size_falls_back_to_nominal():
    g = mask_geometry(84003, 41628, 0.5015, 1.0, actual_size=(42167, 20895))
    assert g.exact is False and g.mode == "nominal" and g.scale == pytest.approx(0.5015)
    assert (g.valid_w, g.valid_h) == (42167, 20895)  # マスクの大きさがそのまま


def test_size_unknown_keeps_the_patch_grid():
    g = mask_geometry(84003, 41628, 0.5015, 1.0)
    assert g.exact is None and g.mode == "patch_grid" and (g.canvas_w, g.canvas_h) == (42166, 20895)


def test_nominal_mode_ignores_the_formula():
    g = mask_geometry(84003, 41628, 0.5015, 1.0, actual_size=(42166, 20895), mode="nominal")
    assert g.mode == "nominal" and g.scale == pytest.approx(0.5015) and g.exact is True


def test_invalid_arguments():
    with pytest.raises(ValueError, match="mode"):
        mask_geometry(1000, 1000, 0.25, 1.5, mode="bogus")
    with pytest.raises(ValueError):
        geometry.patch_size_l0(0.0, 1.5)
    with pytest.raises(ValueError):
        geometry.patch_size_l0(1000.0, 1.5)  # パッチが 1 px に満たない


def test_extent_smaller_than_one_patch_has_only_the_margin():
    p = geometry.patch_size_l0(0.5, 1.5)
    assert geometry.n_patches(p - 1, 0.5, 1.5) == 0
    assert geometry.canvas_size(p - 1, 0.5, 1.5) == int((p - 1) * 0.5 / 1.5)
    g = mask_geometry(p - 1, p - 1, 0.5, 1.5)
    assert (g.valid_w, g.valid_h) == (0, 0)
