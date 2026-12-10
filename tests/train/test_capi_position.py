"""CAPI 型の位置の崩壊の見張り（位置と割り当ての相互情報量と，位置を並べ替えた基準値）の試験．"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pathssl.ssl import position_information
from tests.support.trainers import make_trainer, patch_jepa, synthetic

REPO = Path(__file__).resolve().parents[2]


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _mi_reference(q: torch.Tensor) -> float:
    """同時分布 p(n, c) = q の位置ごとの平均 / N から直接求めた I(位置; 割り当て)．"""
    joint = q.double().mean(0).numpy() / q.shape[1]
    pn, pc = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / (pn * pc)[nz])).sum())


def test_matches_joint_distribution_formula():
    torch.manual_seed(0)
    q = F.softmax(torch.randn(32, 9, 6) + 2.0 * torch.randn(1, 9, 6), dim=-1)  # 位置ごとに偏りがある
    mi, mi0 = position_information(q, _gen())
    assert mi.dtype == torch.float64 and mi.shape == ()
    assert mi.item() == pytest.approx(_mi_reference(q), rel=1e-6)
    assert 0 <= mi0.item() < mi.item()


def test_identical_assignments_have_no_information():
    q = F.softmax(torch.randn(6), dim=0).expand(16, 25, 6)  # 全トークン同じ分布（写しは作らない）
    mi, mi0 = position_information(q, _gen())
    assert mi.item() == pytest.approx(0.0, abs=1e-12) and mi0.item() == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("onehot", [False, True])
def test_position_independent_assignments(onehot):
    """位置と無関係な割り当てでは I は偏りで 0 より大きく出るが，基準値とほぼ同じで，差はほぼ 0．"""
    torch.manual_seed(0)
    b, n, k = 128, 16, 32
    if onehot:
        q = F.one_hot(torch.randint(k, (b, n)), k).float()
    else:
        q = F.softmax(3.0 * torch.randn(b, n, k), dim=-1)
    mi, mi0 = position_information(q, _gen())
    assert mi.item() > 0.02  # 有限の枚数による偏り
    assert abs(mi.item() - mi0.item()) < 0.1 * mi0.item()
    assert abs(mi.item() - mi0.item()) / math.log(n) < 0.01


@pytest.mark.parametrize("k", [8, 16, 40])
def test_position_determined_assignments(k):
    """位置ごとに別のクラスタへの one-hot なら，I は log(min(N, K))，基準値は小さく，差が大きい．"""
    b, n = 64, 16
    q = F.one_hot(torch.arange(n) % k, k).float().expand(b, n, k)
    mi, mi0 = position_information(q, _gen())
    assert mi.item() == pytest.approx(math.log(min(n, k)), rel=1e-9)
    assert mi0.item() < 0.2 * math.log(min(n, k))
    assert (mi - mi0).item() > 0.75 * math.log(min(n, k))


def test_shuffle_is_a_permutation_within_each_image():
    """並べ替えは画像の中の位置の入れ替え（重複して引くのではない）．1 枚なら位置ごとに別の one-hot は並べ替えても
    すべての位置で別のクラスタのまま．画像ごとに位置によらない分布なら，並べ替えても何も変わらない．"""
    n = 12
    q = F.one_hot(torch.arange(n), n).float()[None]
    mi, mi0 = position_information(q, _gen())
    assert mi.item() == pytest.approx(math.log(n)) and mi0.item() == pytest.approx(math.log(n))
    q = F.softmax(torch.randn(10, 1, 5), dim=-1).expand(10, n, 5).contiguous()
    for chunk in (1, 2 ** 28):
        mi, mi0 = position_information(q, _gen(), chunk_bytes=chunk)
        assert mi.item() == pytest.approx(0.0, abs=1e-12) and mi0.item() == pytest.approx(0.0, abs=1e-12)


def test_chunking_and_generator():
    """画像を分けて足し込んでも同じ量になり，乱数は渡した Generator だけから引く（大域の乱数の状態を変えない）．"""
    b, n, k = 96, 16, 16
    q = F.one_hot(torch.arange(n) % k, k).float().expand(b, n, k).contiguous()
    state = torch.get_rng_state()
    vals = [position_information(q, _gen(1), chunk_bytes=c)[1].item() for c in (1, n * k * 4 * 7, 2 ** 28)]
    assert torch.equal(torch.get_rng_state(), state)
    assert max(vals) < 0.2 * math.log(n)  # どの分け方でも並べ替えが効く
    assert position_information(q, _gen(1), chunk_bytes=1)[1].item() == vals[0]  # 同じ種なら同じ値


# ---------------------------------------------------------------------------- GPU が要る試験


def _fixed_view(img, spec, g, color=True):
    x = img[:, :, 84:308, 84:308].float().div(255.0).sub(0.5)
    return x, x


def _trainer(monkeypatch, tmp_path):
    from tests.support.trainers import load_cfg

    patch_jepa(monkeypatch, "single_view", _fixed_view)
    cfg = load_cfg("ca-d12.yaml", overrides=[
        "optim.batch_size=8", "ca.n_clusters=8", "optim.compile=false", "reg.moe_aux.weight=0.0",
        "log.scalar_every=1"])
    dev = torch.device("cuda", 0)
    return make_trainer(cfg, tmp_path, dev, run_dir=tmp_path)


def _batch(tr, seed=0):
    return synthetic(tr, 8, seed)


@pytest.mark.gpu
def test_capi_step_records_position_information(monkeypatch, tmp_path):
    tr = _trainer(monkeypatch, tmp_path)
    b = _batch(tr)
    (r,) = tr.algo.steps([b], 0, False, [[] for _ in tr.moe])
    assert not set(r["parts"]) & {"pos_mi", "pos_mi_shuffled"}  # ログを書かない回は測らない
    tr.opt.zero_grad(set_to_none=True)
    tr.train_step([b])
    sums = tr.rec._sums
    names = ["collapse/pos_mi", "collapse/pos_mi_shuffled", "collapse/pos_mi_excess", "collapse/pos_mi_excess_frac"]
    assert set(names) <= set(sums)
    vals = {k: sums[k].item() for k in names}
    assert all(math.isfinite(v) for v in vals.values())
    assert vals["collapse/pos_mi"] >= 0 and vals["collapse/pos_mi_shuffled"] >= 0
    assert vals["collapse/pos_mi_excess"] == pytest.approx(vals["collapse/pos_mi"] - vals["collapse/pos_mi_shuffled"],
                                                           abs=1e-6)
    assert vals["collapse/pos_mi_excess_frac"] == pytest.approx(vals["collapse/pos_mi_excess"] / math.log(196),
                                                                abs=1e-6)


@pytest.mark.gpu
def test_position_information_does_not_change_training(monkeypatch, tmp_path):
    """同じ種で，指標を測る学習（毎回ログを書く）と測らない学習の割り当て・乱数の状態・更新後の重みが同じ．"""
    from pathssl.ssl import OnlineClustering

    seen: dict[str, list] = {}
    orig = OnlineClustering.assign_grouped

    def run(tag, measure):
        def spy(self, tokens, groups, query, stats=False, generator=None):
            res = orig(self, tokens, groups, query, stats, generator)
            seen.setdefault(tag, []).append((stats, res["targets"].clone(), res["loss"].clone()))
            return res

        monkeypatch.setattr(OnlineClustering, "assign_grouped", spy)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        tr = _trainer(monkeypatch, tmp_path / tag)
        if not measure:
            tr.scalar_every = 10 ** 9
        tr.train_step([_batch(tr, 0)])
        tr.train_step([_batch(tr, 1)])
        w = torch.cat([p.detach().flatten().float() for p in tr.student.parameters()])
        return w, torch.cuda.get_rng_state(0), torch.get_rng_state()

    a = run("with", True)
    c = run("without", False)
    assert [x[0] for x in seen["with"]] == [True, True] and [x[0] for x in seen["without"]] == [False, False]
    for (_, ta, la), (_, tc, lc) in zip(seen["with"], seen["without"]):
        assert torch.equal(ta, tc) and torch.equal(la, lc)  # 割り当てと重心の損失
    assert torch.allclose(a[0], c[0], rtol=1e-4, atol=1e-6)
    assert torch.equal(a[1], c[1]) and torch.equal(a[2], c[2])  # 学習の乱数の流れ
