"""マスクの解像度（µm/px）がスライドごとに違っても，候補の数え上げがマスクの物理的な位置どおりになることの試験．

マスクの MPP は 1.5 µm/px が多いが 1.0 µm/px のものもある（スライドごとにマニフェストの ``mask_mpp`` に入る）．
同じ物理的な配置（スライドの左上から一辺 650 µm の正方形だけが組織）を，1.5 と 1.0 µm/px のマスクで作り，
どちらでも候補の数が物理的な数え方（レベル 0 の位置と µm だけを使い，マスクの倍率を使わない）と一致することを確かめる．
マスクの MPP を 1.5 に決め打ちすると，1.0 µm/px のマスクでは足跡の位置が合わず，この試験は通らない（負の対照も置く）．
"""

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from pathssl.data.core import config
from pathssl.data.core.config import Workspace
from pathssl.data.masks.geometry import mask_geometry
from pathssl.data.tiles import plan
from pathssl.data.tiles.grid import grid_counts, make_grid

MPP0 = 0.25
TISSUE_UM = 650.0  # 組織は左上から一辺 650 µm の正方形
# マスクの MPP -> レベル 0 の一辺．512 px のパッチ 2 枚ぶん（p = int(マスクの MPP / MPP0 × 512)）で，マスクは 1024 × 1024 になる
SLIDES = {1.5: 2 * 3072, 1.0: 2 * 2048}


def physical_candidates(extent: int, side: float, tile_um_tissue: float = TISSUE_UM) -> dict[tuple[int, int], float]:
    """レベル 0 の位置と µm だけで，各候補の組織の割合を求める（マスクの倍率は使わない）．"""
    pos = []
    i = 0
    while round(i * side) + side <= extent:
        pos.append(round(i * side))
        i += 1

    def overlap(x):
        lo, hi = x * MPP0, (x + side) * MPP0
        return max(0.0, min(hi, tile_um_tissue) - max(lo, 0.0)) / (side * MPP0)

    return {(j, i): overlap(pos[i]) * overlap(pos[j]) for j in range(len(pos)) for i in range(len(pos))}


def make_mask(mask_mpp: float) -> np.ndarray:
    n = SLIDES[mask_mpp]
    geom = mask_geometry(n, n, MPP0, mask_mpp)
    assert geom.canvas_w == geom.canvas_h == 1024 and geom.valid_w == 1024  # 余白のない大きさ
    m = np.full((1024, 1024), 7, dtype=np.uint8)
    k = int(round(TISSUE_UM / mask_mpp))  # 650 µm = 1.5 µm/px で 433 px，1.0 µm/px で 650 px
    m[:k, :k] = 1
    return m


@pytest.fixture()
def workspace(tmp_path):
    rows = []
    masks_dir = tmp_path / "masks"
    for i, mm in enumerate(SLIDES):
        rel = f"X/mask_qc/TCGA-XX-000{i}-01Z-00-DX1.aaaa.svs_mask.png"
        (masks_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        m = make_mask(mm)
        Image.fromarray(m, mode="L").save(masks_dir / rel)
        n = SLIDES[mm]
        rows.append(
            {
                "slide_id": f"s{mm}",
                "slide_barcode": f"TCGA-XX-000{i}-01Z-00-DX1",
                "patient_id": f"TCGA-XX-000{i}",
                "project": "TCGA-XX",
                "split": "pretrain",
                "width": n,
                "height": n,
                "mpp": MPP0,
                "mask_file": rel,
                "mask_mpp": mm,
                "mask_width": 1024,
                "mask_height": 1024,
                "included": True,
            }
        )
    root = tmp_path / "work"
    (root / "meta").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "meta" / "slides.parquet", index=False)
    extra = tmp_path / "extra.yaml"

    def make(geometry="patch_grid"):
        extra.write_text(yaml.safe_dump({"plan": {"workers": 1}, "masks": {"geometry": geometry}}), encoding="utf-8")
        cfg = config.load_config([config.DEFAULT_CONFIG, extra], auto_local=False)
        return Workspace(root=root, cfg=cfg, masks_dir=masks_dir)

    return make


def test_the_physical_expectations_are_not_borderline():
    """物理的な数え方で，どの候補の割合も下限（0.60）から十分離れている（画素への丸めで結果が割れない）．"""
    for mm, n in SLIDES.items():
        for target in (0.25, 0.5, 1.0, 2.0):
            side = 392 * target / MPP0
            fr = np.array(list(physical_candidates(n, side).values()))
            assert (np.abs(fr - 0.6) > 0.02).all(), (mm, target)


@pytest.mark.parametrize("geometry", ["patch_grid", "nominal"])
def test_candidates_follow_the_physical_layout_for_both_mask_resolutions(workspace, geometry):
    ws = workspace(geometry)
    res = plan.run_plan(ws, slides_path=ws.root / "meta" / "slides.parquet", workers=1)
    assert res.failures == []
    summary = res.summary.set_index("slide_id")
    assert set(summary["mask_mpp"]) == {1.5, 1.0}
    for mm, n in SLIDES.items():
        row = summary.loc[f"s{mm}"]
        for code, target in ws.cfg.targets:
            side = 392 * target / MPP0
            phys = physical_candidates(n, side)
            expected = sum(1 for v in phys.values() if v >= 0.6)
            assert row[f"n_cand_{code}"] == expected, (mm, code, int(row[f"n_cand_{code}"]), expected)
            assert row[f"n_grid_{code}"] == len(phys)
        # 選んだタイルの組織の割合は物理的な割合に近い（マスクの画素への丸めの範囲）
        sel = plan.load_selected(ws, f"s{mm}")
        m200 = sel[sel["magcode"] == "m200"]
        assert len(m200) == 1 and m200["tissue_frac"].iloc[0] == pytest.approx((TISSUE_UM / 784) ** 2, abs=0.01)
        m100 = sel[sel["magcode"] == "m100"]
        phys = physical_candidates(n, 1568.0)
        want = sorted(v for v in phys.values() if v >= 0.6)
        assert sorted(m100["tissue_frac"]) == pytest.approx(want, abs=0.01)
    # 同じ物理的な配置なので，2 つの解像度で候補の数は同じ（目標 0.25 は 48，0.5 は 9，1.0 は 3，2.0 は 1）
    for code, count in (("m025", 48), ("m050", 9), ("m100", 3), ("m200", 1)):
        assert summary.loc["s1.5", f"n_cand_{code}"] == summary.loc["s1.0", f"n_cand_{code}"] == count, code


def test_assuming_1_5_for_a_1_0_mask_would_be_wrong(workspace):
    """負の対照: 1.0 µm/px のマスクに 1.5 の倍率を当てると，m200 の候補の組織の割合は物理的な 0.687 でなく 1.0 になる．"""
    mask = make_mask(1.0)
    side = 392 * 2.0 / MPP0
    right = make_grid("m200", 2.0, tile=392, mpp0=MPP0, width=SLIDES[1.0], height=SLIDES[1.0], scale=MPP0 / 1.0)
    wrong = make_grid("m200", 2.0, tile=392, mpp0=MPP0, width=SLIDES[1.0], height=SLIDES[1.0], scale=MPP0 / 1.5)
    assert right.side0 == side and right.n_cells == wrong.n_cells == 1

    def frac(g):
        t, _ = grid_counts(lambda y0, y1: mask[y0:y1], 1024, 1024, [g])[0][g.code]
        return float(t[0, 0] / g.area()[0, 0])

    assert frac(right) == pytest.approx((TISSUE_UM / 784) ** 2, abs=0.01)
    assert frac(wrong) == pytest.approx(1.0)  # 足跡が組織の中に収まってしまう
