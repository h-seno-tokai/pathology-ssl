import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from pathssl.patch import nucleus_types as N
from pathssl.patch import probe


def test_sample_pixels_matches_interpolate():
    torch.manual_seed(0)
    for n, size in [(14, 224), (16, 224)]:
        grid = torch.randn(2, 5, n, n)
        up = F.interpolate(grid, size=(size, size), mode="bilinear", align_corners=False)
        yx = torch.randint(0, size, (2, 300, 2))
        yx[0, :4] = torch.tensor([[0, 0], [size - 1, size - 1], [0, size - 1], [size - 1, 0]])
        got = probe.sample_pixels(grid, yx, size)
        want = torch.stack([up[b, :, yx[b, :, 0], yx[b, :, 1]].T for b in range(2)])
        assert torch.allclose(got, want, atol=1e-5)


def test_token_grid_row_major():
    patch = torch.arange(2 * 196 * 3, dtype=torch.float32).view(2, 196, 3)
    g = probe.token_grid(patch)
    assert torch.equal(g[1, :, 2, 5], patch[1, 2 * 14 + 5])


def test_dihedral_positions():
    size = 7
    img = torch.arange(size * size).view(1, size, size)
    pos = N.dihedral_positions(size)
    for t in range(8):
        flat = N.dihedral(img, t).reshape(-1)
        assert torch.equal(flat[torch.from_numpy(pos[t])], torch.arange(size * size))
    assert len({tuple(p) for p in pos}) == 8


def test_logreg_matches_sklearn():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 6)).astype(np.float32)
    for k in (2, 4):
        y = rng.integers(0, k, 400)
        x2 = x + np.eye(6, dtype=np.float32)[y % 6] * 0.8
        w = rng.uniform(0.5, 2.0, 400)
        w = w / w.mean()
        for c in (0.01, 1.0):
            sk = LogisticRegression(C=c, tol=1e-10, max_iter=10000).fit(x2, y, sample_weight=w)
            h = probe.fit_logreg(torch.from_numpy(x2), torch.from_numpy(y), k, c, w=torch.from_numpy(w), tol=1e-9)
            z = h(torch.from_numpy(x2)).numpy()
            zs = sk.decision_function(x2)
            if k == 2:
                assert np.allclose(z[:, 0], zs, atol=2e-3)
            else:  # softmax は列の定数のずれを除いて一致
                assert np.allclose(z - z.mean(1, keepdims=True), zs - zs.mean(1, keepdims=True), atol=2e-3)


def test_usable_edge_band():
    t = pd.DataFrame({"left": [0, 20, 30, 440, 100], "right": [15, 25, 40, 449, 110],
                      "top": [100, 100, 0, 200, 300], "bottom": [110, 110, 12, 210, 310],
                      "type": ["a", "a", "a", "a", None]})
    # L=15，R=440，T=12，B=449: 2 番目（20〜25）は L より内側だが上下は 100〜110 で内側．3 番目は上の端に接する
    assert N.usable(t, ["a"], 450, 450).tolist() == [False, True, False, False, False]


def test_fill_contour_box():
    rr, cc = N.fill_contour([(2, 3), (6, 3), (6, 5), (2, 5)], 10, 10)
    assert (rr.min(), rr.max(), cc.min(), cc.max()) == (3, 5, 2, 6) and len(rr) == 15


def test_logreg_std_chunks_same_as_standardized():
    torch.manual_seed(0)
    x = (torch.randn(1000, 8) * 3 + 1).half()
    y = torch.randint(0, 3, (1000,))
    std = probe.Standardizer.fit(x)
    a = probe.fit_logreg(std(x), y, 3, 0.1, tol=1e-9)
    b = probe.fit_logreg(x, y, 3, 0.1, std=std, tol=1e-9, chunk=97)
    assert torch.allclose(a.weight, b.weight, atol=1e-4) and torch.allclose(a.bias, b.bias, atol=1e-4)


def test_to_half_stops_on_overflow_and_non_finite():
    import pytest

    x = torch.randn(4, 3)
    assert torch.equal(probe.to_half(x, "x"), x.half())
    with pytest.raises(FloatingPointError, match="float16 で溢れる 1"):
        probe.to_half(torch.tensor([1.0, 7.0e4]), "x")
    with pytest.raises(FloatingPointError, match="非有限 1"):
        probe.to_half(torch.tensor([1.0, float("nan")]), "x")


def test_segpath_stops_on_features_that_overflow_float16(tmp_path):
    """SegPath（本番と軽い評価）は，float16 に溜める画素の特徴が溢れると止める（前は inf のまま学習した）．"""
    import pytest
    import torch.nn.functional as F

    from pathssl.eval.label_probe import SegPathProbe
    from tests.support.eval_worlds import fake_segpath_mini

    fake_segpath_mini(tmp_path / "mini.pt")

    class Huge(torch.nn.Module):
        def forward(self, x):
            g = F.avg_pool2d(x, 16).flatten(2).transpose(1, 2)
            return {"cls": g.mean(1), "patch": g * 1.0e6}

    p = SegPathProbe(tmp_path / "mini.pt", torch.device("cpu"), c=[1.0], batch=4, max_iter=5)
    with pytest.raises(FloatingPointError, match="float16 に収まらない"):
        p.evaluate(Huge())
