import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from pathssl.patch import probe
from pathssl.patch import segpath as S
from tests.support.eval_worlds import segpath_archive as _fake


class _Enc:
    """パッチトークン = 16×16 ごとの画素の平均（RGB の 3 次元）．"""

    def __call__(self, x, tag, b):
        g = F.avg_pool2d(x, 16)  # (B, 3, 14, 14)
        return {"patch": g.flatten(2).transpose(1, 2)}


class _Tag:
    name = "fake"


@pytest.mark.eval_golden
def test_cut_and_evaluate(tmp_path):
    arc = _fake(tmp_path)
    out = tmp_path / "tiles"
    idx = S.cut(arc, tmp_path / "ab_fileinfo.csv", out, n_train=2, n_val=5, seed=0, workers=2, log=lambda m: None)
    assert (idx.split == "train").sum() == 18 and (idx.split == "val").sum() == 9 and (idx.split == "test").sum() == 18
    assert set(idx.slide) <= {"ab_Type_10", "ab_Type_11", "ab_Type_12"}
    r = idx.iloc[0]
    he = Image.open(out / r.split / f"{r['name']}_HE.png")
    mk = Image.open(out / r.split / f"{r['name']}_mask.png")
    assert he.size == (224, 224) and he.mode == "RGB" and "icc_profile" not in he.info
    assert mk.size == (224, 224) and mk.mode == "1"
    res = S.evaluate(_Enc(), _Tag(), out, idx, torch.device("cpu"), probe.c_grid(1e-2, 1e2, 3), n_pixels=64,
                     batch=4, workers=0, log=lambda m: None)
    t = res["tiles"]
    assert len(t) == 18 and (t[["tp", "fp", "fn", "tn"]].sum(1) == 224 * 224).all()
    assert S.pooled_dice(t) > 0.7
    b = S.bound(out, idx, 14, torch.device("cpu"), batch=4, workers=0)
    assert 0.7 < S.pooled_dice(b) < 1.0
    from tests.support import eval_golden as EG

    EG.check("patch_segpath", {"index": EG.digest(idx, str(tmp_path)), "evaluate": EG.digest(res, str(tmp_path)),
                               "bound": EG.digest(b, str(tmp_path)),
                               "tiles": EG.tree_digest(out, str(tmp_path))})


def test_per_image_matches_sklearn():
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(1)
    rows, macro_ref = [], []
    cases = [(np.zeros(50, bool), np.zeros(50, bool)), (np.zeros(50, bool), rng.random(50) < 0.1),
             (rng.random(50) < 0.3, np.zeros(50, bool)), (np.ones(50, bool), np.ones(50, bool))]
    cases += [(rng.random(50) < 0.4, rng.random(50) < 0.4) for _ in range(5)]
    for g, p in cases:
        rows.append({"tp": (p & g).sum(), "fp": (p & ~g).sum(), "fn": (~p & g).sum(), "tn": (~p & ~g).sum()})
        macro_ref.append(f1_score(g.astype(int), p.astype(int), average="macro", zero_division=0))
    macro, _ = S.per_image_scores(pd.DataFrame(rows))
    assert np.allclose(macro, macro_ref)


def test_thunder_weights():
    t = pd.DataFrame({"tp": [0, 0, 0, 5], "fp": [0, 1, 0, 0], "fn": [0, 0, 0, 1], "tn": [10, 9, 10, 4]})
    w = S.thunder_weights(t)
    assert np.allclose(w, [10, 10, 10, 10 * max(1.0, 0.75 * 16)])


def test_stratified_images():
    g = pd.DataFrame({"image": [f"s{s}_{i}" for s, n in ((0, 10), (1, 5), (2, 1)) for i in range(n)],
                      "slide": [f"s{s}" for s, n in ((0, 10), (1, 5), (2, 1)) for i in range(n)]})
    rng = np.random.default_rng(0)
    out = S._stratified_images(g, 8, rng)
    per = pd.Series([o.split("_")[0] for o in out]).value_counts()
    assert len(out) == 8 and len(set(out)) == 8 and per["s2"] == 1 and per["s0"] >= per["s1"] >= 1
    assert len(S._stratified_images(g, 100, rng)) == 16
    assert len(S._stratified_images(g, 2, rng)) == 2  # スライドの数より少ないときは比例だけ


@pytest.mark.eval_golden
def test_mini_matches_evaluate(tmp_path):
    from pathssl.train.label_probe import SegPathProbe

    arc = _fake(tmp_path)
    out = tmp_path / "tiles"
    idx = S.cut(arc, tmp_path / "ab_fileinfo.csv", out, n_train=3, n_val=5, seed=0, workers=2, log=lambda m: None)
    d = S.build_mini(out, idx, "ab_Type", 100, 100, 100, n_pixels=64, seed=0, workers=2, log=lambda m: None)
    assert d["images"].shape == (len(idx), 3, 224, 224) and d["images"].dtype == torch.uint8
    assert d["train_yx"].shape == (27, 64, 2) and d["mask_bits"].shape == (len(idx) - 27, 224, 28)
    torch.save(d, tmp_path / "mini.pt")
    cs = probe.c_grid(1e-2, 1e2, 3)
    res = S.evaluate(_Enc(), _Tag(), out, idx, torch.device("cpu"), cs, n_pixels=64, batch=4, workers=0,
                     max_iter=50, log=lambda m: None)

    class Backbone(torch.nn.Module):
        def forward(self, x):
            return _Enc()(x, None, 0)

    p = SegPathProbe(tmp_path / "mini.pt", torch.device("cpu"), c=cs, batch=5, max_iter=50)
    r = p.evaluate(Backbone())
    assert r["probe_extra/segpath_smooth/dice"] == pytest.approx(S.pooled_dice(res["tiles"]), abs=1e-6)
    from tests.support import eval_golden as EG

    EG.check("patch_segpath_mini", {"mini": EG.digest(d, str(tmp_path)), "evaluate": EG.digest(res, str(tmp_path)), "probe": EG.digest(r)})
    assert r["probe_extra/segpath_smooth/log10_c"] == pytest.approx(np.log10(res["C"]))
    assert r["probe_extra/segpath_smooth/val_dice"] == pytest.approx(res["val_dice"][res["C"]], abs=1e-6)
    # 小さくした組（元の画像 1 枚ずつ）でも回る
    d = S.build_mini(out, idx, "ab_Type", 1, 1, 1, n_pixels=64, seed=0, workers=2, log=lambda m: None)
    assert (d["split"] == 0).sum() == 9 and (d["split"] == 2).sum() == 9


def test_evaluate_stops_on_features_that_overflow_float16(tmp_path):
    """本番の SegPath の評価は，float16 に溜める学習の画素の特徴が溢れると止める（前は inf のまま学習した）．"""

    class Huge(_Enc):
        def __call__(self, x, tag, b):
            return {"patch": super().__call__(x, tag, b)["patch"] * 1.0e6}

    arc = _fake(tmp_path)
    out = tmp_path / "tiles"
    idx = S.cut(arc, tmp_path / "ab_fileinfo.csv", out, n_train=2, n_val=5, seed=0, workers=1, log=lambda m: None)
    with pytest.raises(FloatingPointError, match="float16 に収まらない"):
        S.evaluate(Huge(), _Tag(), out, idx, torch.device("cpu"), [1.0], n_pixels=16, batch=4, workers=0,
                   log=lambda m: None)
