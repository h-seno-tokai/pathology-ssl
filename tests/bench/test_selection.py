"""候補の計算，選択，分割，指標．"""

import numpy as np
import pytest

from pathssl.bench import cases as C
from pathssl.bench import grid as G
from pathssl.bench import metrics as M


def _brute_all_tissue(mask, x0, side, scale, y0):
    xa, xb = int(np.rint(x0 * scale)), int(np.rint((x0 + side) * scale))
    ya, yb = int(np.rint(y0 * scale)), int(np.rint((y0 + side) * scale))
    if xa < 0 or ya < 0 or xb > mask.shape[1] or yb > mask.shape[0] or xb <= xa or yb <= ya:
        return False
    return bool((mask[ya:yb, xa:xb] == 1).all())


@pytest.mark.parametrize("seed", [0, 1])
def test_tile_candidates_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    scale = 0.26
    w0, h0 = 5000, 3700
    mask = np.where(rng.random((int(h0 * scale) // 20 + 1, int(w0 * scale) // 20 + 1)) < 0.97, 1, 7).astype(np.uint8)
    mask = np.kron(mask, np.ones((20, 20), np.uint8))[: int(h0 * scale) - 3, : int(w0 * scale) - 2]
    c = G.tile_candidates(mask, w0, h0, scale)
    expect = [(x, y) for y in range(0, h0 - 447, 448) for x in range(0, w0 - 447, 448)
              if _brute_all_tissue(mask, x, 448, scale, y)]
    assert list(zip(c.x.tolist(), c.y.tolist())) == expect  # 行の順
    assert len(expect) > 0


def test_region_candidates_respect_allowed_cells():
    scale = 0.25
    w0 = h0 = 3000
    mask = np.ones((750, 750), np.uint8)
    every = G.region_candidates(mask, w0, h0, scale)
    assert every.x.min() >= 32 and (every.x + 256).max() <= w0
    allowed = G.allowed_grid([(0, 0), (0, 1), (1, 0), (1, 1)])  # [0, 1920) の正方形
    some = G.region_candidates(mask, w0, h0, scale, allowed)
    assert 0 < len(some) < len(every)
    assert ((some.x + 256) <= 1920).all() and ((some.y + 256) <= 1920).all()
    assert ((every.x + 256 <= 1920) & (every.y + 256 <= 1920)).sum() == len(some)


def test_choose_is_deterministic_and_sorted():
    c = G.Candidates(np.arange(500), np.zeros(500, np.int64))
    a = G.choose(c, "case7", 100, G.TILE_SALT, G.TILE_CODE)
    b = G.choose(c, "case7", 100, G.TILE_SALT, G.TILE_CODE)
    assert (a == b).all() and len(a) == 100 and (np.diff(a) > 0).all()
    assert not (a == G.choose(c, "case8", 100, G.TILE_SALT, G.TILE_CODE)).all()
    assert len(G.choose(G.Candidates(np.arange(5), np.zeros(5, np.int64)), "x", 25, G.REGION_SALT, G.REGION_CODE)) == 5


def test_folds_are_reproducible_and_stratified():
    ids = [f"c{i:03d}" for i in range(100)]
    labels = ["a"] * 40 + ["b"] * 35 + ["c"] * 25
    f1 = C.assign_folds(ids, labels)
    perm = np.random.default_rng(0).permutation(100)
    f2 = C.assign_folds([ids[i] for i in perm], [labels[i] for i in perm])
    assert (f1[perm] == f2).all()  # 入力の順によらない
    assert set(f1) == {1, 2, 3, 4, 5}
    for k in range(1, 6):
        tr, va, te = C.fold_roles(f1, k)
        assert not (tr & va).any() and not (tr & te).any() and (tr | va | te).all()
        assert (te == (f1 == k)).all() and (va == (f1 == k % 5 + 1)).all()
        assert sum(labels[i] == "a" for i in np.flatnonzero(te)) == 8


def test_balanced_selection():
    ids = [f"c{i}" for i in range(12)]
    labels = ["a"] * 6 + ["b"] * 4 + ["c"] * 2
    eligible = np.ones(12, bool)
    eligible[0] = False
    s = C.balanced_selection(ids, labels, eligible)
    assert s.sum() == 6 and not s[0]
    assert (s == C.balanced_selection(ids, labels, eligible)).all()


def test_scan_group():
    assert C.scan_group("0.26253500000000002", "03/01/2022") == "0.262535|2022-03"


def test_bootstrap_and_maes():
    idx = M.bootstrap_indices(50)
    assert (idx == M.bootstrap_indices(50)).all() and idx.shape == (2000, 50)
    v = np.linspace(0, 1, 50)
    mean, lo, hi = M.bootstrap_ci(v, idx)
    assert lo < mean < hi and mean == pytest.approx(0.5)
    y = np.random.default_rng(0).poisson(5, size=(200, 3)).astype(float)
    base = M.median_baseline(y)
    assert M.normalized_mae(y, np.repeat(base[None], 200, 0), base) == pytest.approx(1.0)
    assert M.normalized_mae(y, y, base) == 0.0
    p = np.full((4, 3), 1 / 3)
    assert M.accuracy([0, 1, 2, 0], [0, 1, 1, 0]) == 0.75
    assert M.confusion(np.array([0, 1, 2, 0]), np.array([0, 1, 1, 0]), 3).sum() == 4
    assert M.auroc(np.array([0, 1, 2, 0]), p) == pytest.approx(0.5)
