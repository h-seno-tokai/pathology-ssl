"""細胞核の種類の本評価（``pathssl.patch.nucleus_types.run``）の交差検証: C を選ぶ内側の組は学習用の症例だけでできていて，
C の選択は評価用の組の特徴に依らない．特徴は合成（核の種類の one-hot に雑音を足したもの）．"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from pathssl.patch import nucleus_types as N
from tests.support.eval_worlds import nuclei_data

CS = [1e-3, 1e-1, 1e1]


def _inputs(seed: int = 0):
    d = nuclei_data()
    lab = np.asarray(d["nuclei"]["label"])
    n, npix, dim = len(lab), 4, 6
    g = torch.Generator().manual_seed(seed)
    plan = {"nucleus": np.repeat(np.arange(n)[:, None], npix, 1), "label": np.repeat(lab[:, None], npix, 1)}

    def feats(nuc_of_row):
        y = torch.from_numpy(lab[nuc_of_row])
        return torch.nn.functional.one_hot(y, dim).float() + 1.5 * torch.randn(len(y), dim, generator=g)

    ftrain = feats(plan["nucleus"].reshape(-1))
    eval_nuc = np.repeat(np.arange(n), np.diff(d["pix_off"]))
    return d, plan, ftrain, feats(eval_nuc), eval_nuc


def test_inner_folds_use_only_the_training_cases(monkeypatch):
    d, plan, ftrain, feval, _ = _inputs()
    case = np.asarray(d["nuclei"]["case"])
    fits, preds = [], []
    real_fit, real_pred = N.Fitter.fit, N.Fitter.predict_nuclei

    def fit(self, cases, cs, max_iter=1000):
        fits.append(sorted(cases))
        return real_fit(self, cases, cs, max_iter)

    def pred(self, std, head, nuclei):
        preds.append(sorted(set(case[nuclei])))
        return real_pred(self, std, head, nuclei)

    monkeypatch.setattr(N.Fitter, "fit", fit)
    monkeypatch.setattr(N.Fitter, "predict_nuclei", pred)
    folds = [["k0"], ["k1", "k2"]]
    inner = 2
    N.run(d, plan, ftrain, feval, folds, torch.device("cpu"), CS, inner=inner, max_iter=50, log=lambda s: None)
    per_fit, per_pred = inner + 1, inner * len(CS) + 1  # 予測は内側の組ごとに C の候補の数だけ
    assert len(fits) == len(folds) * per_fit and len(preds) == len(folds) * per_pred
    for fi, test in enumerate(folds):
        train = sorted({"k0", "k1", "k2", "k3"} - set(test))
        f, p = fits[fi * per_fit:(fi + 1) * per_fit], preds[fi * per_pred:(fi + 1) * per_pred]
        for k in range(inner):  # 内側: 学習も検証も学習用の症例だけ，検証の症例は学習に入らない
            for v in p[k * len(CS):(k + 1) * len(CS)]:
                assert set(f[k]) < set(train) and set(v) <= set(train) and not set(f[k]) & set(v)
        assert sorted({c for v in p[:-1] for c in v}) == train  # 内側の検証で学習用の症例を一巡する
        assert f[inner] == train and p[-1] == sorted(test)  # 選んだ C で学習用のすべてから学習し，評価用を予測する


def test_c_selection_does_not_look_at_the_evaluation_fold():
    d, plan, ftrain, feval, eval_nuc = _inputs()
    case = np.asarray(d["nuclei"]["case"])
    kw = dict(inner=3, max_iter=50, log=lambda s: None)
    a = N.run(d, plan, ftrain, feval, [["k0"]], torch.device("cpu"), CS, **kw)
    noisy = feval.clone()
    rows = torch.from_numpy(case[eval_nuc] == "k0")
    noisy[rows] = 10.0 * torch.randn(int(rows.sum()), feval.shape[1], generator=torch.Generator().manual_seed(1))
    b = N.run(d, plan, ftrain, noisy, [["k0"]], torch.device("cpu"), CS, **kw)
    pd.testing.assert_frame_equal(a["inner"], b["inner"])
    assert a["folds"].C.tolist() == b["folds"].C.tolist()
    assert a["folds"].inner_macro_f1.tolist() == b["folds"].inner_macro_f1.tolist()
    assert a["folds"].macro_f1.tolist() != b["folds"].macro_f1.tolist()  # 評価用の値は変わる（特徴を変えた効き目）
