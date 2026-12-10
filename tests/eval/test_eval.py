"""評価: 実効的な次元，k 近傍法，ルーティングの統計．"""

import numpy as np
import pytest
import torch

from pathssl.eval.metrics import effective_rank, knn_balanced_accuracy
from pathssl.eval.routing import (adjusted_within_r2, benjamini_hochberg, decompose, hellinger, permutation_test,
                                 within_r2)
from pathssl.train.records import conditional_mi, normalized_mi


def test_effective_rank_bounds():
    torch.manual_seed(0)
    assert effective_rank(torch.ones(50, 8)) == pytest.approx(1.0, abs=1e-3)
    q, _ = torch.linalg.qr(torch.randn(64, 8))
    assert effective_rank(q * 8 ** 0.5) == pytest.approx(8.0, rel=1e-3)


def test_knn_excludes_same_patient():
    z = torch.tensor([[1.0, 0], [1, 0.01], [0, 1], [0.01, 1]])
    y = torch.tensor([0, 0, 1, 1])
    assert knn_balanced_accuracy(z, y, torch.arange(4), k=1) == 1.0
    # 同じ患者の点しか近くにないと，遠い点のラベルで当てることになる
    assert knn_balanced_accuracy(z, y, torch.tensor([0, 0, 1, 1]), k=1) == 0.0


def test_within_r2_and_permutation():
    rng = np.random.default_rng(0)
    strata = np.repeat([0, 1], 40)
    labels = np.tile(np.repeat([0, 1], 20), 2)
    y = rng.normal(size=(80, 3)) * 0.1
    y[:, 0] += labels * 2.0 + strata * 5.0
    r2, p = permutation_test(y, labels, strata, n_perm=200)
    assert r2 > 0.9 and p < 0.01
    r2_null, p_null = permutation_test(rng.normal(size=(80, 3)), labels, strata, n_perm=200)
    assert r2_null < 0.2 and p_null > 0.01
    assert within_r2(y, strata, strata) == 0.0


def test_within_r2_common_effect():
    # スライドを層とした倍率: スライドと倍率の組に 1 行ずつで，一部のスライドには 40x がない
    rng = np.random.default_rng(0)
    slides = np.repeat(np.arange(60), 4)
    mags = np.tile(np.arange(4), 60)
    keep = ~((slides % 3 == 0) & (mags == 0))
    slides, mags = slides[keep], mags[keep]
    y = rng.normal(size=(60, 3))[slides] * 3.0 + rng.normal(size=(len(slides), 3)) * 0.1
    assert within_r2(y, mags, slides) == pytest.approx(1.0)  # 組ごとの平均では常に 1
    y_eff = y.copy()
    y_eff[:, 0] += mags * 1.0
    r2, p = permutation_test(y_eff, mags, slides, n_perm=200, common=True)
    assert r2 > 0.9 and p < 0.01
    r2_null, p_null = permutation_test(y, mags, slides, n_perm=200, common=True)
    assert r2_null < 0.1 and p_null > 0.01


def test_adjusted_within_r2_null():
    # ラベルが無関係なら，調整する前は (c - S)/(n - S) ほど正に偏り，調整済みは 0 前後になる
    rng = np.random.default_rng(0)
    strata = np.repeat([0, 1, 2], 30)
    labels = rng.integers(0, 4, 90)
    raw, adj = [], []
    for _ in range(300):
        y = rng.normal(size=(90, 3))
        r2 = within_r2(y, labels, strata)
        raw.append(r2)
        adj.append(adjusted_within_r2(r2, labels, strata))
    assert np.mean(raw) == pytest.approx(9 / 87, abs=0.02)
    assert abs(np.mean(adj)) < 0.02
    slides = np.repeat(np.arange(40), 4)
    mags = np.tile(np.arange(4), 40)
    adj = [adjusted_within_r2(within_r2(rng.normal(size=(160, 3)), mags, slides, common=True), mags, slides, common=True)
           for _ in range(300)]
    assert abs(np.mean(adj)) < 0.02


def test_decompose_and_hellinger():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, 200)
    b = rng.integers(0, 4, 200)
    y = np.stack([a * 1.0, b * 0.0], 1) + rng.normal(size=(200, 2)) * 0.1
    d = decompose(y, {"a": a, "b": b})
    assert d["unique_a"] > 0.9 and abs(d["unique_b"]) < 0.02
    h = hellinger(np.array([[1, 3], [0, 0]]))
    assert np.allclose((h[0] ** 2).sum(), 1.0) and np.allclose(h[1], 0)


def test_benjamini_hochberg():
    q = benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.5]))
    assert np.allclose(q, [0.04, 0.16 / 3, 0.16 / 3, 0.5])


def test_normalized_mi():
    assert normalized_mi(np.array([[10, 0], [0, 10]])) == pytest.approx(1.0)
    assert normalized_mi(np.array([[5, 5], [5, 5]])) == pytest.approx(0.0, abs=1e-12)
    assert conditional_mi(np.array([[10, 0], [0, 10], [5, 5], [5, 5]]), np.array([0, 0, 1, 1])) == pytest.approx(0.5)


def test_effective_rank_centered_needs_enough_rows():
    """中心化した RankMe: 枚数が次元の 4 倍に足りなければ測らない．共通の平均の成分（全行に足したベクトル）は数えない．"""
    from pathssl.eval.metrics import effective_rank, effective_rank_centered

    g = torch.Generator().manual_seed(0)
    z = torch.randn(400, 32, generator=g) * torch.linspace(0.1, 1, 32)
    assert effective_rank_centered(z[:100]) is None and effective_rank_centered(z[:128]) is not None
    shifted = z + 50.0 * torch.ones(32)
    assert effective_rank(shifted) < 2.0 < effective_rank_centered(shifted)  # 中心化しないと平均の成分が支配する
    assert effective_rank_centered(shifted) == pytest.approx(effective_rank_centered(z), rel=1e-4)


def test_probe_records_centered_rankme_with_new_names():
    """固定したタイルの評価は，ホールドアウトのタイルをまとめた中心化した RankMe を新しい名前（probe/rankme_centered，
    probe_mean/rankme_centered）で記録し，倍率ごとの古い名前（probe/rankme/<倍率>）は記録しない．"""
    from pathssl.backbone import build_vit
    from pathssl.train.probe import Probe

    torch.manual_seed(0)
    vit = build_vit({"preset": "D12", "width": 16, "depth": 1, "heads": 2, "patch": 8, "img_size": 16}).eval()
    n = 160
    p = Probe.__new__(Probe)
    p.images = torch.randint(0, 256, (n, 3, 16, 16), generator=torch.Generator().manual_seed(0), dtype=torch.uint8)
    p.device, p.batch, p.n = torch.device("cpu"), 64, n
    ar = torch.arange(n)
    p.attr = {"mag": ar % 4, "part": (ar >= 140).long(), "project": ar % 3, "organ": ar % 2, "institution": (ar // 2) % 3,
              "patient": ar // 2}
    p.map_idx = []

    class Rec:
        enabled = False

        def write_scalars(self, step, d):
            pass

    out = p.evaluate(vit, 1, Rec())
    assert {"probe/rankme_centered", "probe_mean/rankme_centered"} <= set(out)
    # ホールドアウトの行（part 0）だけで測る（交差ブロックの行を混ぜない）
    from pathssl.eval.metrics import effective_rank_centered

    feats, _ = p.features(vit)
    hold = p.attr["part"] == 0
    for key, z in (("probe/rankme_centered", feats), ("probe_mean/rankme_centered", p.last_means)):
        assert out[key] == pytest.approx(effective_rank_centered(z[hold]), rel=1e-6)
        assert out[key] != pytest.approx(effective_rank_centered(z), rel=1e-6)
    assert not any(k.startswith(("probe/rankme/", "probe_mean/rankme/")) for k in out)


def test_old_probe_module_reexports_the_normalization():
    """別の import の道（``pathssl.train.probe`` の MEAN，STD．報告書の台本が使う）が今も読める．"""
    from pathssl.train import augment
    from pathssl.train.probe import MEAN, STD

    assert (MEAN, STD) == (augment.MEAN, augment.STD)
