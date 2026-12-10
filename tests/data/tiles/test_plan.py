import json
import math
import operator

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from pathssl.data import __main__ as entry
from pathssl.data.core import config
from pathssl.data.masks import geometry
from pathssl.data.tiles import plan
from pathssl.data.tiles.allocate import allocate, remainder_order, select_indices, selection_keys, water_fill_cap
from pathssl.data.tiles.grid import (
    _column_counts,
    footprint,
    grid_counts,
    grid_positions,
    make_grid,
    target_available,
    tile_side_l0,
)
from tests.data.support.plan_world import World, brute_counts

# --------------------------------------------------------------------------- 候補の格子


def reference_positions(extent, side):
    out, i = [], 0
    while True:
        x = round(i * side)
        if x + side > extent:
            return out
        out.append(x)
        i += 1


@pytest.mark.parametrize(
    "extent, side",
    [(1000, 392.0), (1000, 100.5), (1000, 2.5), (30000, 784 / 0.2527 * 0.2527), (99136, 392 * 0.5 / 0.2527), (500, 600.0), (392, 392.0), (391.9, 392.0)],
)
def test_grid_positions_match_the_python_round_definition(extent, side):
    assert grid_positions(extent, side).tolist() == reference_positions(extent, side)


def test_grid_positions_examples():
    assert grid_positions(1000, 392.0).tolist() == [0, 392]  # 784 + 392 > 1000
    assert grid_positions(1176, 392.0).tolist() == [0, 392, 784]  # ちょうど収まる
    assert grid_positions(1175, 392.0).tolist() == [0, 392]
    # 偶数丸め: 2.5 → 2，7.5 → 8，12.5 → 12
    assert grid_positions(15, 2.5).tolist() == [0, 2, 5, 8, 10, 12]
    assert grid_positions(14, 2.5).tolist() == [0, 2, 5, 8, 10]  # 12 + 2.5 > 14
    assert grid_positions(100, 200.0).size == 0
    assert grid_positions(100, 0.0).size == 0


def test_grid_positions_are_increasing_and_inside():
    rng = np.random.default_rng(0)
    for _ in range(50):
        side = float(rng.uniform(5, 800))
        extent = int(rng.integers(100, 120_000))
        x = grid_positions(extent, side)
        assert (np.diff(x) > 0).all() and (x + side <= extent).all()
        # 次の格子点は収まらない
        assert round(len(x) * side) + side > extent


@pytest.mark.parametrize(
    "mpp0, target, tol, ok",
    [
        (0.25, 0.25, 1.10, True),
        (0.2527, 0.25, 1.10, True),  # 少しだけ粗い
        (0.275, 0.25, 1.10, True),  # ちょうど境目
        (0.2751, 0.25, 1.10, False),
        (0.5, 0.25, 1.10, False),  # 20x のスライドに 0.25 は作らない（拡大になる）
        (0.5015, 0.5, 1.10, True),
        (0.55, 0.5, 1.10, True),
        (0.56, 0.5, 1.10, False),
        (0.5, 1.0, 1.10, True),
        (1.1, 1.0, 1.10, True),
        (1.2, 1.0, 1.10, False),
        (0.25, 2.0, 1.10, True),
        (0.2527, 0.25, 1.0, False),  # 許容 1.0 なら目標より粗いものは作らない
    ],
)
def test_target_available(mpp0, target, tol, ok):
    assert target_available(mpp0, target, tol) is ok


def test_tile_side_and_footprint_mapping():
    assert tile_side_l0(392, 0.5, 0.25) == 784.0
    assert tile_side_l0(392, 0.25, 0.2527) == pytest.approx(387.8, abs=0.1)
    side = tile_side_l0(392, 0.5, 0.25)
    xs = grid_positions(3000, side)
    assert xs.tolist() == [0, 784, 1568]
    a, b = footprint(xs, side, 1 / 6)
    # [round(x * r), round((x + side) * r)): 130.67 → 131，261.33 → 261，392.0 → 392
    assert a.tolist() == [0, 131, 261]
    assert b.tolist() == [131, 261, 392]
    # 位置が整数でも足跡の幅は 1 px 変わりうる
    assert (b - a).tolist() == [131, 130, 131]


def test_footprint_uses_the_given_scale():
    side = 392.0
    a, b = footprint(np.array([0, 392, 784]), side, 512 / 1020)
    assert a.tolist() == [0, 197, 394] and b.tolist() == [197, 394, 590]  # 196.77，393.54，590.35


# --------------------------------------------------------------------------- 画素数の数え上げ（総当たりと突き合わせる）


def random_mask(rng, h, w, pad_w=0, pad_h=0):
    m = rng.choice(8, size=(h, w), p=[0.0, 0.45, 0.05, 0.03, 0.02, 0.02, 0.08, 0.35]).astype(np.uint8)
    # 塊を作る（画素ごとのランダムだけでは割合が 0.45 付近に寄るので）
    m[: h // 3, : w // 3] = 1
    m[h // 2 :, w // 2 :] = 7
    m[h // 4 : h // 4 + 7, :] = rng.choice([1, 3, 6], size=(7, w)).astype(np.uint8)
    if pad_w:
        m[:, w - pad_w :] = 0
    if pad_h:
        m[h - pad_h :, :] = 0
    return m


def make_grids(width, height, mpp0, scale, targets=((("m025"), 0.25), ("m050", 0.5), ("m100", 1.0), ("m200", 2.0)), tile=392):
    return [make_grid(c, t, tile=tile, mpp0=mpp0, width=width, height=height, scale=scale) for c, t in targets]


@pytest.mark.slow
@pytest.mark.parametrize(
    "seed, width, height, mpp0, scale, mask_wh, pad",
    [
        (0, 40_000, 30_000, 0.2527, 0.168, (6720, 5040), (0, 0)),
        (1, 40_001, 29_999, 0.25, 512 / 3072, (6700, 5000), (13, 7)),  # 余白（値 0）あり
        (2, 16_000, 12_000, 0.5015, 512 / 1020, (8050, 6015), (21, 9)),  # 非整数の side0
        (3, 20_000, 20_000, 0.2, 0.31, (6000, 6000), (0, 0)),  # マスクが足りず足跡がはみ出す
    ],
)
def test_grid_counts_match_brute_force(seed, width, height, mpp0, scale, mask_wh, pad):
    rng = np.random.default_rng(seed)
    mw, mh = mask_wh
    mask = random_mask(rng, mh, mw, *pad)
    grids = make_grids(width, height, mpp0, scale)
    got, vmax = grid_counts(lambda y0, y1: mask[y0:y1], mw, mh, grids)
    assert vmax == 7
    assert set(got) == {g.code for g in grids}
    for g in grids:
        t, a = got[g.code]
        bt, ba = brute_counts(mask, g)
        assert t.shape == (g.n_y, g.n_x) and t.dtype == np.uint32
        assert np.array_equal(t, bt) and np.array_equal(a, ba), g.code
    if seed == 3:  # 足跡がマスクの外にはみ出す候補がある（その分は背景）
        assert any((g.yb > mh).any() or (g.xb > mw).any() for g in grids)


def test_grid_counts_reads_each_row_at_most_once():
    rng = np.random.default_rng(5)
    mask = random_mask(rng, 3000, 2000)
    calls = []

    def read(y0, y1):
        calls.append((y0, y1))
        return mask[y0:y1]

    grid_counts(read, 2000, 3000, make_grids(40_000, 40_000, 0.5, 0.25))
    spans = sorted(calls)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))  # 重ならない


def test_grid_counts_handles_empty_grids_and_tiny_masks():
    g = make_grid("m200", 2.0, tile=392, mpp0=0.25, width=1000, height=1000, scale=0.2)  # 一辺 3136 > 1000: 候補なし
    assert g.n_cells == 0
    out, vmax = grid_counts(lambda y0, y1: np.zeros((y1 - y0, 10), np.uint8), 10, 10, [g])
    assert out["m200"][0].shape == (0, 0) and vmax == 0


def test_column_counts_with_tall_strips():
    ind = np.zeros((70_000, 3), dtype=bool)
    ind[:, 1] = True
    ind[:5, 2] = True
    assert _column_counts(ind).tolist() == [0, 70_000, 5]
    assert _column_counts(ind[:100]).tolist() == [0, 100, 5]


def test_background_is_the_rest():
    rng = np.random.default_rng(9)
    mask = random_mask(rng, 600, 800, 10, 5)
    g = make_grids(8000, 6000, 0.25, 0.1, targets=(("m100", 1.0),), tile=392)[0]
    t, a = grid_counts(lambda y0, y1: mask[y0:y1], 800, 600, [g])[0]["m100"]
    area = g.area()
    bg = np.zeros_like(area)
    for j in range(g.n_y):
        for i in range(g.n_x):
            sub = mask[g.ya[j] : g.yb[j], g.xa[i] : g.xb[i]]
            bg[j, i] = int(((sub == 0) | (sub == 7)).sum())
    assert np.array_equal(area - t.astype(np.int64) - a.astype(np.int64), bg)  # 背景 = 面積 − 組織 − アーチファクト


# --------------------------------------------------------------------------- 候補の下限（組織の割合）


class _Npz(dict):
    """``np.load`` の戻り値のように，``files`` と添字で配列を渡す（``candidate_arrays`` の試験用）．"""

    @property
    def files(self):
        return list(self.keys())


def _scan_of(mask, grid):
    tissue, artifact = grid_counts(lambda y0, y1: mask[y0:y1], mask.shape[1], mask.shape[0], [grid])[0][grid.code]
    z = {f"{grid.code}_{k}": getattr(grid, k) for k in ("xa", "xb", "ya", "yb")}
    return _Npz({**z, f"{grid.code}_tissue": tissue, f"{grid.code}_artifact": artifact})


def _ten_by_ten_grid(n_cells):
    """一辺 392 px の候補が ``n_cells`` 個並び，足跡がちょうど 10 × 10 画素になる格子（マスクの 1 画素が 39.2 px）．"""
    return make_grid("m050", 0.5, tile=392, mpp0=0.5, width=392 * n_cells, height=392, scale=10 / 392)


def test_the_minimum_tissue_fraction_is_inclusive_and_the_denominator_is_the_footprint():
    min_frac = float(config.load_config([config.DEFAULT_CONFIG], auto_local=False).at("tiles.min_tissue_frac"))
    assert min_frac == 0.6
    g = _ten_by_ten_grid(4)
    assert g.xa.tolist() == [0, 10, 20, 30] and g.xb.tolist() == [10, 20, 30, 40] and g.ya.tolist() == [0] and g.yb.tolist() == [10]
    mask = np.full((10, 40), geometry.BACKGROUND, dtype=np.uint8)
    for cell, n_tissue in enumerate((60, 59, 61, 50)):  # 100 画素の足跡の 60%，59%，61%，50%
        block = np.zeros(100, dtype=bool)
        block[:n_tissue] = True
        mask[:, cell * 10 : (cell + 1) * 10][block.reshape(10, 10)] = geometry.TISSUE
    ca = plan.candidate_arrays(_scan_of(mask, g), "m050", min_frac)
    assert ca["tissue"].ravel().tolist() == [60, 59, 61, 50] and ca["area"].ravel().tolist() == [100] * 4
    assert ca["cand"].tolist() == [0, 2]  # ちょうど 60% は候補（以上），59% は候補でない


def test_a_footprint_that_hangs_over_the_mask_edge_is_divided_by_its_whole_area():
    g = _ten_by_ten_grid(4)
    mask = np.full((10, 35), geometry.TISSUE, dtype=np.uint8)  # マスクは 3.5 候補ぶんだけ．全面が組織
    ca = plan.candidate_arrays(_scan_of(mask, g), "m050", 0.6)
    # 4 つ目の足跡 x = [30, 40) のうち，マスクの中は 5 列（50 画素）．足跡全体の 100 画素で割るので 50% で，候補でない
    assert ca["tissue"].ravel().tolist() == [100, 100, 100, 50] and ca["area"].ravel().tolist() == [100] * 4
    assert ca["frac"].ravel().tolist() == [1.0, 1.0, 1.0, 0.5] and ca["cand"].tolist() == [0, 1, 2]
    mask6 = np.full((10, 36), geometry.TISSUE, dtype=np.uint8)  # 6 列（60 画素）ならちょうど 60% で候補
    assert plan.candidate_arrays(_scan_of(mask6, g), "m050", 0.6)["cand"].tolist() == [0, 1, 2, 3]


# --------------------------------------------------------------------------- 水位法


def test_water_fill_example():
    counts = np.array([1, 2, 3, 10])
    assert water_fill_cap(counts, 8) == (2, 1)  # 1+2+2+2 = 7 <= 8 < 9 = 1+2+3+3
    order = [3, 2, 1, 0]  # 余りは n_s > c のうち先頭（2 → 添字 3 の 10 枚のスライド）へ
    assert allocate(counts, 2, 1, order).tolist() == [1, 2, 2, 3]
    assert allocate(counts, 2, 1, [2, 3, 1, 0]).tolist() == [1, 2, 3, 2]


def test_water_fill_edge_cases():
    assert water_fill_cap([5, 5, 5], None) == (None, 0)
    assert allocate([5, 0, 7], None, 0, []).tolist() == [5, 0, 7]
    # 上限が要らないとき（スライドがない，候補の合計が総数以下）は上限なし．以前は max(n_s)（スライドがなければ 0）を返し，ホールドアウトを切っていた
    assert water_fill_cap([], 100) == (None, 0)
    assert water_fill_cap([0, 0], 100) == (None, 0)
    assert water_fill_cap([3, 4], 7) == (None, 0)  # 全部取って総数に届く
    assert water_fill_cap([3, 4], 100) == (None, 0)  # 候補が足りない（足りない分は配れない）
    assert water_fill_cap([3, 4], 0) == (0, 0)
    assert water_fill_cap([5, 5, 5], 7) == (2, 1)
    assert water_fill_cap([5, 5, 5], 15) == (None, 0)
    assert water_fill_cap([5, 5, 5], 14) == (4, 2)


def test_water_fill_properties():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = rng.integers(1, 60)
        counts = rng.integers(0, 400, size=n) * rng.integers(0, 2, size=n)
        total = int(rng.integers(0, int(counts.sum()) + 200))
        cap, rem = water_fill_cap(counts, total)
        alloc = allocate(counts, cap, rem, list(rng.permutation(n)))
        assert (alloc <= counts).all() and (alloc >= 0).all()
        if counts.sum() >= total:
            assert alloc.sum() == total  # 取れるなら総数にちょうど届く
            assert rem == 0 if cap is None else (0 <= rem < max(1, int((counts > cap).sum())) or rem == 0)
        else:
            assert alloc.sum() == counts.sum() and rem == 0  # 全部取る
        # c は最大: c + 1 では総数を超える
        if cap is not None and counts.sum() > total:
            assert np.minimum(counts, cap).sum() <= total < np.minimum(counts, cap + 1).sum()


def test_water_fill_cap_is_monotone_in_total():
    rng = np.random.default_rng(2)
    counts = rng.integers(0, 500, size=80)
    caps = [water_fill_cap(counts, t)[0] for t in range(0, int(counts.sum()) + 50, 37)]
    caps = [np.inf if c is None else c for c in caps]  # 上限なしは最も大きい上限
    assert caps == sorted(caps) and caps[-1] == np.inf


def test_without_a_cap_a_holdout_slide_keeps_all_its_candidates():
    """事前学習の候補が総数に届かないとき，上限は決まらない（以前は max(n_pre) = 4 になり，候補が 10 あるホールドアウトも 4 枚に切られた）．"""
    slides = pd.DataFrame({"slide_id": ["p1", "p2", "h1"], "split": ["pretrain", "pretrain", "holdout"]})
    counts = {sid: {"n_cand": {"m050": n}} for sid, n in (("p1", 3), ("p2", 4), ("h1", 10))}
    settings = plan.PlanSettings(
        tile=392, targets=(("m050", 0.5),), tolerance=1.1, min_tissue_frac=0.6, geometry="patch_grid", select_salt="s", remainder_salt="r", totals={"m050": 100}
    )
    caps, quotas = plan.compute_caps(slides, counts, settings)
    info = caps["m050"]
    assert info["cap"] is None and info["remainder"] == 0 and info["pretrain"]["assigned"] == 7 and info["pretrain"]["shortfall"] == 93
    assert info["pretrain"]["n_capped"] == 0 and info["holdout"]["assigned"] == 10
    assert quotas == {"p1": {"m050": 3}, "p2": {"m050": 4}, "h1": {"m050": 10}}
    # 候補が総数を超えるなら，これまでどおり有限の上限（ホールドアウトにも同じ上限）
    settings2 = plan.PlanSettings(
        tile=392, targets=(("m050", 0.5),), tolerance=1.1, min_tissue_frac=0.6, geometry="patch_grid", select_salt="s", remainder_salt="r", totals={"m050": 5}
    )
    caps2, quotas2 = plan.compute_caps(slides, counts, settings2)
    assert caps2["m050"]["cap"] == 2 and caps2["m050"]["remainder"] == 1 and quotas2["h1"]["m050"] == 2


def test_remainder_goes_to_slides_above_the_cap_only():
    counts = np.array([2, 9, 9, 9, 1])
    cap, rem = water_fill_cap(counts, 14)  # c = 3: 2+3+3+3+1 = 12，余り 2
    assert (cap, rem) == (3, 2)
    alloc = allocate(counts, cap, rem, [4, 0, 3, 2, 1])
    assert alloc.tolist() == [2, 3, 4, 4, 1]  # 順序の 4（1 枚）と 0（2 枚）は c 以下なので飛ばし，3 と 2 が +1
    assert alloc.sum() == 14


def test_remainder_order_is_deterministic_and_depends_on_salt_and_code():
    ids = [f"slide-{i}" for i in range(30)]
    a = remainder_order(ids, "m025", "moevit-remainder-v1")
    assert a == remainder_order(list(ids), "m025", "moevit-remainder-v1")
    assert sorted(a) == list(range(30))
    assert a != remainder_order(ids, "m050", "moevit-remainder-v1")
    assert a != remainder_order(ids, "m025", "other-salt")
    assert remainder_order(["a", "b", "c", "d"], "m025", "moevit-remainder-v1") == [3, 0, 1, 2]  # 固定した値


# --------------------------------------------------------------------------- 選択


def test_selection_is_deterministic_and_golden():
    cand = np.arange(10)
    assert select_indices("moevit-select-v1", "slide-a", "m025", cand, 3).tolist() == [1, 4, 6]
    assert select_indices("moevit-select-v1", "slide-a", "m025", cand, 3).tolist() == [1, 4, 6]
    # 固定した値: 乱数の実装や種の作り方が変わると，同じ設定で選ばれるタイルが変わってしまうのを検知する
    assert selection_keys("moevit-select-v1", "slide-a", "m025", 2).tolist() == [14590777287849975530, 11593020647254831260]
    assert select_indices("moevit-select-v1", "slide-b", "m025", cand, 3).tolist() == [3, 8, 9]
    assert select_indices("moevit-select-v1", "slide-a", "m050", cand, 3).tolist() == [1, 3, 6]


def test_selection_is_nested_sorted_and_unique():
    rng = np.random.default_rng(3)
    cand = np.sort(rng.choice(100_000, size=5000, replace=False))
    prev = np.zeros(0, dtype=int)
    for k in (0, 1, 10, 200, 4999, 5000, 7000):
        s = select_indices("salt", "s1", "m100", cand, k)
        assert len(s) == min(k, 5000) and len(set(s.tolist())) == len(s)
        assert (np.diff(s) > 0).all() and np.isin(s, cand).all()
        assert np.isin(prev, s).all()  # 枚数を増やしても先に選ばれたものは残る
        prev = s


def test_selection_depends_on_slide_target_and_salt():
    cand = np.arange(1000)
    base = select_indices("s", "slide-1", "m025", cand, 100)
    for other in (
        select_indices("s", "slide-2", "m025", cand, 100),
        select_indices("s", "slide-1", "m050", cand, 100),
        select_indices("t", "slide-1", "m025", cand, 100),
    ):
        assert not np.array_equal(base, other)


def test_selection_is_roughly_uniform():
    n, k, trials = 40, 10, 400
    hits = np.zeros(n)
    for t in range(trials):
        hits[select_indices("salt", f"slide-{t}", "m025", np.arange(n), k)] += 1
    p = k / n
    sd = math.sqrt(trials * p * (1 - p))
    assert np.abs(hits - trials * p).max() < 4.5 * sd  # どの候補も 4.5 σ 以内


# --------------------------------------------------------------------------- 通しの試験（作り物のスライドとマスク）


@pytest.fixture()
def world(tmp_path):
    return World(tmp_path)


def read_selected(ws, sid):
    return plan.load_selected(ws, sid)


def test_end_to_end_plan(world):
    ws = world.workspace()
    res = world.run(ws, workers=1)
    assert res.failures == []
    caps = json.loads((ws.plan / "caps.json").read_text(encoding="utf-8"))
    assert caps["n_slides"] == 12 and caps["targets"].keys() == {"m025", "m050", "m100", "m200"}
    summary = pd.read_parquet(ws.plan / "summary.parquet")
    assert len(summary) == 12 and "slide-excluded" not in set(summary["slide_id"])  # included のスライドだけ
    assert (summary["plan_status"] == "ok").all() and summary["geometry_exact"].all()
    assert set(summary["geometry"]) == {"patch_grid"}

    pre_ids = list(summary.loc[summary["split"] == "pretrain", "slide_id"])
    for code, _ in ws.cfg.targets:
        info = caps["targets"][code]
        n_pre, n_hold = [], []
        for sid in summary["slide_id"]:
            exp = world.expected_counts(sid, code, ws)
            row = summary[summary["slide_id"] == sid].iloc[0]
            n = 0 if exp is None else len(exp[4])
            assert row[f"n_cand_{code}"] == n, (sid, code)  # 候補の数は総当たりと一致
            assert row[f"avail_{code}"] == (exp is not None)
            (n_pre if sid in pre_ids else n_hold).append(n)
        # 水位法: 上限は総当たりの候補数から決まる
        cap, rem = water_fill_cap(n_pre, info["total"])
        assert (info["cap"], info["remainder"]) == (cap, rem)
        sel_pre = summary.loc[summary["split"] == "pretrain", f"n_sel_{code}"]
        sel_hold = summary.loc[summary["split"] == "holdout", f"n_sel_{code}"]
        if info["total"] is not None and sum(n_pre) >= info["total"]:
            assert sel_pre.sum() == info["total"]
        else:
            assert sel_pre.sum() == sum(n_pre)  # 足りないときは全部
        if cap is not None:
            assert (sel_hold.to_numpy() == np.minimum(n_hold, cap)).all()  # ホールドアウトは同じ上限で余りなし
        else:
            assert (sel_hold.to_numpy() == np.asarray(n_hold)).all()  # 上限なしならホールドアウトも全部
        assert info["pretrain"]["assigned"] == sel_pre.sum() and info["holdout"]["assigned"] == sel_hold.sum()

    # 選ばれたタイルの中身: 組織の割合は下限以上で，数え直した値と一致する
    for sid in summary["slide_id"]:
        sel = read_selected(world.workspace(), sid)
        assert list(sel.columns) == list(plan.SELECTED_COLUMNS)
        for code, g in sel.groupby("magcode"):
            g_exp, t, a, area, cand = world.expected_counts(sid, code, ws)
            assert len(g) == summary.loc[summary["slide_id"] == sid, f"n_sel_{code}"].iloc[0]
            flat = (g["iy"].to_numpy().astype(np.int64) * g_exp.n_x) + g["ix"].to_numpy()
            assert np.isin(flat, cand).all() and len(set(flat.tolist())) == len(flat)
            assert (g["tissue_frac"] >= 0.6 - 1e-6).all()
            assert (g["tissue_px"].to_numpy() == t.ravel()[flat]).all() and (g["artifact_px"].to_numpy() == a.ravel()[flat]).all()
            assert (g["area_px"].to_numpy() == area.ravel()[flat]).all()
            assert np.allclose(g["tissue_frac"] + g["artifact_frac"] + g["background_frac"], 1.0, atol=1e-5)
            assert (g["x"].to_numpy() == g_exp.xs[g["ix"].to_numpy()]).all() and (g["y"].to_numpy() == g_exp.ys[g["iy"].to_numpy()]).all()
            assert (g["side0"] == g_exp.side0).all() and (g["target_mpp"] == g_exp.target).all()
            # 並びは (iy, ix) の昇順
            assert (np.diff(flat) > 0).all()
    # 0.25 は 20x のスライドにない
    x20 = summary[summary["mpp"] == 0.5]
    assert (x20["n_cand_m025"] == 0).all() and (x20["n_sel_m025"] == 0).all() and not x20["avail_m025"].any()
    text = (ws.plan / "summary.txt").read_text(encoding="utf-8")
    assert "m025" in text and "プロジェクト別" in text


def test_total_none_selects_every_candidate(world):
    ws = world.workspace()
    world.run(ws, workers=1)
    summary = pd.read_parquet(ws.plan / "summary.parquet")
    assert (summary["n_sel_m200"] == summary["n_cand_m200"]).all()
    caps = json.loads((ws.plan / "caps.json").read_text(encoding="utf-8"))["targets"]["m200"]
    assert caps["total"] is None and caps["cap"] is None and caps["all_candidates"] is True


def test_plan_is_deterministic_and_independent_of_the_worker_count(world, tmp_path):
    ws1 = world.workspace(root=tmp_path / "w1")
    ws2 = world.workspace(root=tmp_path / "w2")
    world.run(ws1, workers=1)
    world.run(ws2, workers=2)  # spawn のプロセスプール
    c1 = json.loads((ws1.plan / "caps.json").read_text(encoding="utf-8"))
    c2 = json.loads((ws2.plan / "caps.json").read_text(encoding="utf-8"))
    c1.pop("created_at"), c2.pop("created_at")
    assert c1 == c2
    for sid in world.slides["slide_id"].iloc[:-1]:
        a, b = read_selected(ws1, sid), read_selected(ws2, sid)
        pd.testing.assert_frame_equal(a, b)
    s1, s2 = pd.read_parquet(ws1.plan / "summary.parquet"), pd.read_parquet(ws2.plan / "summary.parquet")
    cols = [c for c in s1.columns if c.startswith(("n_", "avail_"))]
    pd.testing.assert_frame_equal(s1[cols], s2[cols])


def test_rerun_skips_finished_scans_and_notices_changes(world):
    ws = world.workspace()
    settings = plan.PlanSettings.from_config(ws.cfg)
    slides = plan.load_slides(ws.slides_parquet, None)
    world.run(ws, workers=1)
    jobs, skipped = plan.scan_jobs(ws, slides, settings, rescan=False)
    assert jobs == [] and skipped == 12
    assert len(plan.scan_jobs(ws, slides, settings, rescan=True)[0]) == 12
    # 下限だけを変えても数え直さない（割り当てと選択はやり直す）
    ws2 = world.workspace(tiles={"min_tissue_frac": 0.8})
    assert plan.scan_jobs(ws2, slides, plan.PlanSettings.from_config(ws2.cfg), rescan=False)[0] == []
    before = pd.read_parquet(ws.plan / "summary.parquet")
    world.run(ws2, workers=1)
    after = pd.read_parquet(ws.plan / "summary.parquet")
    assert after["n_cand_m050"].sum() < before["n_cand_m050"].sum()
    # マスクの座標の決め方を変えると数え直す
    ws3 = world.workspace(masks={"geometry": "nominal"})
    assert len(plan.scan_jobs(ws3, slides, plan.PlanSettings.from_config(ws3.cfg), rescan=False)[0]) == 12
    # マスクのファイルが変わると，そのスライドだけ数え直す
    first = slides.iloc[0]
    path = ws.masks_dir / first["mask_file"]
    m = world.masks[first["slide_id"]].copy()
    m[0, 0] = 1
    Image.fromarray(m, mode="L").save(path, compress_level=0)
    jobs, skipped = plan.scan_jobs(ws, slides, settings, rescan=False)
    assert [j.slide_id for j in jobs] == [first["slide_id"]] and skipped == 11


def test_geometry_mode_changes_footprints_but_not_availability(world):
    ws_a = world.workspace(root=world.root.parent / "wa")
    ws_n = world.workspace(root=world.root.parent / "wn", masks={"geometry": "nominal"})
    world.run(ws_a, workers=1)
    world.run(ws_n, workers=1)
    a, n = pd.read_parquet(ws_a.plan / "summary.parquet"), pd.read_parquet(ws_n.plan / "summary.parquet")
    assert set(a["geometry"]) == {"patch_grid"} and set(n["geometry"]) == {"nominal"}
    assert (a["n_grid_m050"] == n["n_grid_m050"]).all() and (a["avail_m050"] == n["avail_m050"]).all()
    # 切り捨てが起きる（1.5/0.5015×512 が整数でない）gbm の 2 枚だけ倍率が違う
    assert (n["mask_scale"] <= a["mask_scale"]).all() and (n["mask_scale"] < a["mask_scale"]).sum() == 2


def test_mask_with_an_unexpected_size_falls_back_to_nominal(world):
    sid = "slide-0"
    row = world.slides[world.slides["slide_id"] == sid].iloc[0]
    m = np.pad(world.masks[sid], ((0, 3), (0, 5)))  # 余白を足して大きさを式からずらす
    Image.fromarray(m, mode="L").save(world.masks_dir / row["mask_file"])
    df = pd.read_parquet(world.root / "meta" / "slides.parquet")
    df.loc[df["slide_id"] == sid, ["mask_width", "mask_height"]] = [m.shape[1], m.shape[0]]
    df.to_parquet(world.root / "meta" / "slides.parquet", index=False)
    ws = world.workspace()
    world.run(ws, workers=1)
    s = pd.read_parquet(ws.plan / "summary.parquet").set_index("slide_id")
    assert s.loc[sid, "geometry"] == "nominal" and not s.loc[sid, "geometry_exact"]
    assert s.loc["slide-1", "geometry"] == "patch_grid"


def test_failed_scan_is_reported_and_can_be_skipped(world):
    ws = world.workspace()
    (ws.masks_dir / world.slides.loc[3, "mask_file"]).unlink()
    res = world.run(ws, workers=1)
    assert [f["slide_id"] for f in res.failures] == ["slide-3"] and "FileNotFoundError" in res.failures[0]["error"]
    assert not (ws.plan / "caps.json").exists()  # 割り当てには進まない
    res = world.run(ws, workers=1, allow_failures=True)
    s = pd.read_parquet(ws.plan / "summary.parquet").set_index("slide_id")
    assert s.loc["slide-3", "plan_status"] == "failed" and s.loc["slide-3", "n_cand_m050"] == 0
    assert s.loc["slide-4", "plan_status"] == "ok"


def test_projects_filter_and_limit(world):
    ws = world.workspace()
    only = plan.load_slides(ws.slides_parquet, ["TCGA-BB"])
    assert set(only["project"]) == {"TCGA-BB"} and len(only) == 4
    assert len(plan.load_slides(ws.slides_parquet, None, limit=5)) == 5
    world.run(ws, projects=["TCGA-BB"], workers=1)
    caps = json.loads((ws.plan / "caps.json").read_text(encoding="utf-8"))
    assert caps["projects"] == ["TCGA-BB"] and caps["n_slides"] == 4


def test_cli_runs_end_to_end(world, capsys):
    argv = [
        "plan", "--work-dir", str(world.root), "--masks-dir", str(world.masks_dir), "--config", str(config.DEFAULT_CONFIG), "--config", str(world.extra),
        "--workers", "1", "--projects", "BB",
    ]
    assert entry.main(argv) == 0
    caps = json.loads((world.root / "plan" / "caps.json").read_text(encoding="utf-8"))
    assert caps["projects"] == ["TCGA-BB"]
    assert "倍率ごとの上限" in capsys.readouterr().out


def test_cli_help_lists_options(capsys):
    with pytest.raises(SystemExit) as e:
        entry.main(["plan", "--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for opt in ("--projects", "--workers", "--rescan", "--no-scan", "--allow-failures", "--slides"):
        assert opt in out


def test_no_scan_reuses_existing_results(world):
    ws = world.workspace()
    world.run(ws, workers=1)
    first = pd.read_parquet(ws.plan / "summary.parquet")
    world.run(ws, workers=1, scan=False)
    again = pd.read_parquet(ws.plan / "summary.parquet")
    cols = [c for c in first.columns if c.startswith("n_")]
    pd.testing.assert_frame_equal(first[cols], again[cols])


def test_recipe_keys_for_plan_and_geometry_validation(tmp_path):
    cfg = config.load_config([config.DEFAULT_CONFIG], auto_local=False)
    assert cfg.at("masks.geometry") == "patch_grid" and cfg.at("plan.workers") == 24
    assert plan.PlanSettings.from_config(cfg).codes() == ["m025", "m050", "m100", "m200"]
    bad = tmp_path / "bad.yaml"
    bad.write_text("masks:\n  geometry: bogus\n", encoding="utf-8")
    with pytest.raises(ValueError, match="masks.geometry"):
        config.load_config([config.DEFAULT_CONFIG, bad], auto_local=False)


def test_scan_rejects_masks_that_are_not_8_bit_gray_or_differ_from_the_manifest(world):
    ws = world.workspace()
    rows = world.slides
    Image.new("RGB", (int(rows.loc[1, "mask_width"]), int(rows.loc[1, "mask_height"]))).save(ws.masks_dir / rows.loc[1, "mask_file"])
    Image.new("L", (10, 10)).save(ws.masks_dir / rows.loc[2, "mask_file"])  # マニフェストと違う大きさ
    res = world.run(ws, workers=1)
    errors = {f["slide_id"]: f["error"] for f in res.failures}
    assert set(errors) == {"slide-1", "slide-2"}
    assert "8 bit グレースケール" in errors["slide-1"] and "マニフェスト" in errors["slide-2"]


def test_load_slides_rejects_included_rows_without_a_mask(world):
    df = pd.read_parquet(world.root / "meta" / "slides.parquet")
    df.loc[3, "mask_file"] = None
    path = world.root / "meta" / "slides_bad.parquet"
    df.to_parquet(path, index=False)
    with pytest.raises(SystemExit, match="欠けている"):
        plan.load_slides(path, None)
    df.loc[3, "included"] = False  # 対象外なら構わない
    df.to_parquet(path, index=False)
    assert len(plan.load_slides(path, None)) == 11


def test_read_helpers(world):
    ws = world.workspace()
    world.run(ws, workers=1)
    assert plan.selected_path(ws, "slide-0") == ws.plan / "selected" / "slide-0.parquet"
    assert list(plan.load_selected(ws, "slide-0").columns) == list(plan.SELECTED_COLUMNS)
    caps = plan.load_caps(ws)["targets"]
    assert caps["m100"]["cap"] is not None  # 候補が総数（40）を超える倍率は有限の上限
    assert caps["m050"]["cap"] is None and caps["m050"]["pretrain"]["shortfall"] > 0  # 候補が総数（300）に届かない倍率は上限なし


def test_pool_runs_more_tasks_than_any_per_worker_limit():
    """ワーカーを件数で入れ替える設定（max_tasks_per_child）だと，全員がその件数に達した所で止まる．入れ替えずに全部終わる．"""
    got = []
    plan.run_pool(operator.neg, list(range(450)), 2, lambda job, res: got.append((job, res)))
    assert sorted(got) == [(i, -i) for i in range(450)]
    seq = []
    plan.run_pool(operator.neg, [1, 2, 3], 1, lambda job, res: seq.append((job, res)))
    assert seq == [(1, -1), (2, -2), (3, -3)]  # workers=1 は同じプロセスで順に
    plan.run_pool(operator.neg, [], 4, lambda job, res: seq.append(None))
    assert len(seq) == 3
