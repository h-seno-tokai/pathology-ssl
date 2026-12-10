"""CAPI 型の探索で足した 3 つの設定の試験．

1. 隠し方 ``random_squares``（SimMIM の無作為の塊＋roll）: 規則を書き下した参照 ``_squares_ref`` に同じ乱数を与えると，
   同じ位置を隠す．隠す枚数は round(256 × 割合)，見える番号は昇順，隠す番号は無作為な順（その後の ``rng.permutation``），どの位置もほぼ同じ確率で隠れる．
2. 予測する数の基 ``query.base``: total なら全体の位置の数 × 割合（256 × 0.2 → int で 51）を隠し方と割合によらず予測し，
   隠した数が下回る設定は学習を始める前に止まる．hidden（既定）は今までの式のまま．
3. C の行の長さと g の固定（``ca.fix_centroid_norm``，``ca.fix_head_g``）: 固定すると teacher の logit が cos + b，student の
   head の出力が cos になる（float32 の経路と速い経路（bf16，compile と同じ式）の両方．勾配は正規化を通した autograd と同じ）．
   固定しない既定は公開コードの形（C x̂ + b，g を学習）のまま．
4. 既定の値（base hidden，固定しない）を明示しても，書かないときとビット単位で同じ学習になる（同じ乱数で 2 回の更新の後の
   重みと記録が一致）．
"""

from __future__ import annotations

import math
import re
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pathssl.masking import MASKS, make_masks, n_pred
from pathssl.masking.blocks import random_square_masks
from pathssl.ssl import L2NormLinear, OnlineClustering, position_groups
from tests.support import golden as G
from tests.support.trainers import make_trainer, synthetic

GRID = 16


# ---------------------------------------------------------------------------- 1. 隠し方


def _squares_ref(rng: np.random.Generator, r: float, b: int, grid: int = GRID) -> np.ndarray:
    """隠し方の規則を書き下した参照（真が隠す (grid, grid)）．"""
    n = math.ceil(grid / b)
    order = []
    for u in rng.permutation(n * n):
        y0, x0 = (u // n) * b, (u % n) * b
        order += [y * grid + x for y in range(y0, min(y0 + b, grid)) for x in range(x0, min(x0 + b, grid))]
    m = np.zeros(grid * grid, dtype=bool)
    m[order[:int(round(grid * grid * r))]] = True
    return np.roll(m.reshape(grid, grid), (int(rng.integers(grid)), int(rng.integers(grid))), (0, 1))


def test_random_squares_registered():
    mk = MASKS["random_squares"]
    assert mk.keys == ("vis", "hid") and mk.args == ("mask_ratio", "block_size", "roll")


@pytest.mark.parametrize("b", [2, 3, 4, 5])
@pytest.mark.parametrize("r", [0.3, 0.35, 0.5, 0.65, 0.7])
def test_random_squares_matches_plan_script(b, r):
    """同じ種の乱数を与えると，参照と同じ位置を隠す（1 枚ずつ．batch が 2 以上なら，各画像の隠し方の後に隠す番号の
    並べ替えを 1 回引く）．"""
    for seed in range(40):
        out = make_masks("random_squares", {"mask_ratio": r, "block_size": b, "roll": True},
                         np.random.default_rng(seed), 1, GRID)
        got = np.zeros(GRID * GRID, dtype=bool)
        got[out["hid"][0].numpy()] = True
        assert (got.reshape(GRID, GRID) == _squares_ref(np.random.default_rng(seed), r, b)).all()
    rng, ref_rng = np.random.default_rng(7), np.random.default_rng(7)
    out = make_masks("random_squares", {"mask_ratio": r, "block_size": b}, rng, 5, GRID)
    for i in range(5):
        want = _squares_ref(ref_rng, r, b).reshape(-1)
        hid = ref_rng.permutation(np.flatnonzero(want))
        assert np.array_equal(out["hid"][i].numpy(), hid)
        assert np.array_equal(out["vis"][i].numpy(), np.flatnonzero(~want))


@pytest.mark.parametrize("b", [2, 4])
@pytest.mark.parametrize("r,n", [(0.35, 90), (0.5, 128), (0.65, 166)])
def test_random_squares_counts_and_order(b, r, n):
    vis, hid = random_square_masks(np.random.default_rng(0), 64, GRID, r, b)
    assert vis.shape == (64, 256 - n) and hid.shape == (64, n) and vis.dtype == np.int64
    for v, h in zip(vis, hid):
        assert np.array_equal(np.sort(np.concatenate([v, h])), np.arange(256))
        assert np.array_equal(v, np.sort(v))
    assert not all(np.array_equal(h, np.sort(h)) for h in hid)  # 隠す番号は無作為な順


def test_random_squares_blocks_without_roll_and_uniform_with_roll():
    """roll なしでは塊が左上から区切った格子にそろい（最後の塊だけ一部），roll ありでは位置ごとの隠れる率がほぼ一様．"""
    vis, hid = random_square_masks(np.random.default_rng(0), 50, GRID, 0.5, 4, roll=False)
    for h in hid:
        m = np.zeros(256, dtype=bool)
        m[h] = True
        blocks = m.reshape(4, 4, 4, 4).transpose(0, 2, 1, 3).reshape(16, 16).sum(1)  # 塊ごとの隠した数
        assert set(blocks.tolist()) <= {0, 16} and (blocks == 16).sum() == 8
    _, hid = random_square_masks(np.random.default_rng(1), 4000, GRID, 0.35, 4)
    freq = np.bincount(hid.reshape(-1), minlength=256) / 4000
    assert abs(freq.mean() - 90 / 256) < 1e-9 and freq.min() > 0.31 and freq.max() < 0.39


def test_random_squares_bad_args_stop():
    with pytest.raises(ValueError, match="block_size"):
        random_square_masks(np.random.default_rng(0), 1, GRID, 0.5, 0)
    with pytest.raises(ValueError, match="隠す枚数"):
        random_square_masks(np.random.default_rng(0), 1, GRID, 0.001, 2)


# ---------------------------------------------------------------------------- 2. 予測する数


def _method(query: dict, mask: dict | None = None):
    from pathssl.methods.capi import CapiMethod

    cfg = {"query": query, "mask": mask or {"kind": "random_squares", "mask_ratio": 0.5, "block_size": 2},
           "ssl": {"method": "ca"}}
    return CapiMethod(types.SimpleNamespace(cfg=cfg, spec=types.SimpleNamespace(grid=GRID)))


@pytest.mark.parametrize("hidden", [90, 128, 166])
def test_query_base_total_gives_51(hidden):
    m = _method({"select": "first", "count": "int", "ratio": 0.2, "base": "total"})
    assert m.query_count(hidden) == 51
    m = _method({"select": "first", "count": "int", "ratio": 0.2})  # base を書かなければ隠した数が基
    assert m.query_count(hidden) == int(hidden * 0.2)
    m = _method({"select": "first", "count": "int", "ratio": 0.2, "base": "hidden"})
    assert m.query_count(hidden) == n_pred("int", hidden, 0.2)
    m = _method({"select": "first", "count": "ceil", "ratio": 0.05, "base": "hidden"})
    assert m.query_count(hidden) == n_pred("ceil", hidden, 0.05)


def test_query_base_total_stops_when_fewer_hidden():
    m = _method({"select": "first", "count": "int", "ratio": 0.2, "base": "total"})
    with pytest.raises(ValueError, match="超える"):
        m.query_count(50)
    m = _method({"select": "first", "count": "int", "ratio": 0.2, "base": "total"},
                {"kind": "random_squares", "mask_ratio": 0.15, "block_size": 2})
    with pytest.raises(ValueError, match="超える"):
        m.check_query_count()  # 隠すのは round(256 × 0.15) = 38 個
    _method({"select": "first", "count": "int", "ratio": 0.2, "base": "total"},
            {"kind": "random_squares", "mask_ratio": 0.35, "block_size": 4}).check_query_count()


def test_query_base_rejects_unknown_value():
    from pathssl.train.config import load_train_config

    with pytest.raises(ValueError, match="query.base"):
        load_train_config([G.CURRENT_BASE], overrides=["query.base=all"])


# ---------------------------------------------------------------------------- 3. C と g の長さの固定


def _oc(unit: bool, dtype=torch.float32, compile=False, k=12, dim=8, device="cpu"):
    torch.manual_seed(0)
    oc = OnlineClustering(dim, k, sinkhorn_iters=3, dtype=dtype, compile=compile, unit_centroids=unit)
    with torch.no_grad():
        oc.bias.copy_(torch.randn(k) * 0.1)
        oc.centroids.mul_(torch.rand(k, 1) * 3 + 0.2)  # 行ごとに長さを散らす
    return oc.to(device)


def _assign(oc, tokens, groups, query):
    oc.zero_grad(set_to_none=True)
    res = oc.assign_grouped(tokens, groups, query, stats=True, generator=torch.Generator().manual_seed(3))
    return res, oc.centroids.grad.clone(), oc.bias.grad.clone()


def test_default_logits_are_the_public_form():
    """固定しない既定は公開コードの形 l = C x / ||x|| + b（ビット単位）．"""
    oc = _oc(False)
    x = torch.randn(5, 7, 8)
    want = F.normalize(x.float(), dim=-1) @ oc.centroids.float().T + oc.bias.float()
    assert torch.equal(oc.logits(x), want)
    assert not torch.allclose(oc.logits(x) - oc.bias, F.cosine_similarity(x[..., None, :], oc.centroids, dim=-1))


def test_unit_logits_are_cosine_plus_bias_and_scale_free():
    oc = _oc(True)
    x = torch.randn(5, 7, 8)
    cos = F.cosine_similarity(x[..., None, :], oc.centroids[None, None], dim=-1)
    torch.testing.assert_close(oc.logits(x), cos + oc.bias, rtol=1e-5, atol=1e-6)
    before = oc.logits(x)
    with torch.no_grad():
        oc.centroids.mul_(torch.rand(12, 1) * 10 + 0.1)  # 行の長さを変えても logit は変わらない
    torch.testing.assert_close(oc.logits(x), before, rtol=1e-5, atol=1e-6)


def _case(n=12, b=20, dim=8):
    g = torch.Generator().manual_seed(5)
    tokens = torch.randn(b, n, dim, generator=g)
    query = torch.stack([torch.randperm(n, generator=g)[:5] for _ in range(b)])
    return tokens, query


@pytest.mark.parametrize("n_groups", [12, 3, 1])
def test_unit_fast_path_matches_autograd_float32(monkeypatch, n_groups):
    """unit_centroids の速い経路（式から作る勾配を正規化の微分で C に戻す）を float32 で使うと，float32 の autograd の経路と
    同じ割り当て，損失，C と b の勾配になる（compile と同じ呼び方．CPU ではコンパイルしない）．"""
    import pathssl.ssl.jepa as J

    monkeypatch.setattr(J, "_cluster_group_compiled", lambda: J._cluster_group)
    tokens, query = _case()
    groups = position_groups(12, n_groups, torch.Generator().manual_seed(1))
    ref, gc_ref, gb_ref = _assign(_oc(True), tokens, groups, query)
    got, gc, gb = _assign(_oc(True, compile=True), tokens, groups, query)
    torch.testing.assert_close(got["targets"], ref["targets"], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(got["loss"], ref["loss"], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(gc, gc_ref, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(gb, gb_ref, rtol=1e-4, atol=1e-6)
    assert got["clusters_used"] == ref["clusters_used"]
    # 長さの方向の勾配は 0（C_k · ∂L/∂C_k = 0）
    oc = _oc(True)
    radial = (gc * oc.centroids.detach()).sum(-1) / oc.centroids.detach().norm(dim=-1)
    assert radial.abs().max() < 1e-6 * gc.norm()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_default_fast_path_does_not_normalize(monkeypatch, dtype):
    """既定（unit_centroids なし）の速い経路は C を正規化しない: 行の長さを散らした C で，float32 なら既定の autograd の経路と
    同じ割り当てと勾配，bf16 でも C を正規化した場合とは割り当てが大きく違う．"""
    import pathssl.ssl.jepa as J

    monkeypatch.setattr(J, "_cluster_group_compiled", lambda: J._cluster_group)
    tokens, query = _case(b=64, dim=32)
    groups = position_groups(12, 1)
    ref, gc_ref, _ = _assign(_oc(False, dim=32), tokens, groups, query)
    got, gc, _ = _assign(_oc(False, dtype=dtype, compile=True, dim=32), tokens, groups, query)
    unit, _, _ = _assign(_oc(True, dtype=dtype, compile=True, dim=32), tokens, groups, query)
    tv_ref = (0.5 * (got["targets"].float() - ref["targets"]).abs().sum(-1)).mean()
    tv_unit = (0.5 * (got["targets"].float() - unit["targets"].float()).abs().sum(-1)).mean()
    if dtype == torch.float32:
        torch.testing.assert_close(got["targets"], ref["targets"], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(gc, gc_ref, rtol=1e-4, atol=1e-6)
    assert tv_ref < 0.04 and tv_unit > 0.2


def test_unit_targets_are_sinkhorn_of_cosine_over_temperature():
    """固定すると，割り当ては (cos + b) / τ_t の Sinkhorn-Knopp（C の行の長さによらない）．"""
    from pathssl.ssl.jepa import sinkhorn_knopp

    tokens, query = _case()
    groups = position_groups(12, 1)
    oc = _oc(True)
    res, _, _ = _assign(oc, tokens, groups, query)
    cos = F.cosine_similarity(tokens[..., None, :], oc.centroids.detach()[None, None], dim=-1) + oc.bias.detach()
    q = sinkhorn_knopp((cos / oc.temp_teacher).reshape(-1, 12), 3, False).view(20, 12, 12)
    torch.testing.assert_close(res["targets"], q.gather(1, query[..., None].expand(-1, -1, 12)), rtol=1e-4, atol=1e-6)
    with torch.no_grad():
        oc.centroids.mul_(5.0)
    res2, _, _ = _assign(oc, tokens, groups, query)
    torch.testing.assert_close(res2["targets"], res["targets"], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("compile", [False, True])
def test_unit_bf16_path(monkeypatch, compile):
    """bf16 の速い経路（公開コードと同じ精度）: 固定した形は，C を先に C / ||C|| にした既定の形と同じ入力になり，割り当てと
    損失はビット単位で同じ，C の勾配はその勾配を正規化の微分 (g − (g·ĉ) ĉ) / ||C|| で戻したもの．float32 の経路との差は
    既定の形の bf16 の試験（test_capi_speed）と同じく丸めの差だけ（閾値はそちらと同じ）．"""
    import pathssl.ssl.jepa as J

    if compile:
        monkeypatch.setattr(J, "_cluster_group_compiled", lambda: J._cluster_group)
    tokens, query = _case(b=64, dim=32)
    groups = position_groups(12, 1)
    unit = _oc(True, dtype=torch.bfloat16, compile=compile, dim=32)
    got, gc, gb = _assign(unit, tokens, groups, query)
    plain = _oc(False, dtype=torch.bfloat16, compile=compile, dim=32)
    c = unit.centroids.detach().float()
    with torch.no_grad():
        plain.centroids.copy_(F.normalize(c, dim=-1))
    ref, gc_plain, gb_plain = _assign(plain, tokens, groups, query)
    assert got["targets"].dtype == torch.bfloat16
    assert torch.equal(got["targets"], ref["targets"]) and torch.equal(got["loss"], ref["loss"])
    assert torch.equal(gb, gb_plain)
    u = F.normalize(c, dim=-1)
    torch.testing.assert_close(gc, (gc_plain - (gc_plain * u).sum(-1, keepdim=True) * u) / c.norm(dim=-1, keepdim=True),
                               rtol=1e-5, atol=1e-7)
    f32, gc32, _ = _assign(_oc(True, dim=32), tokens, groups, query)
    tv = 0.5 * (got["targets"].float() - f32["targets"]).abs().sum(-1)
    assert tv.mean() < 0.04 and tv.flatten().quantile(0.99) < 0.5
    assert float((gc - gc32).norm() / gc32.norm()) < 0.2


def test_head_g_fixed_gives_cosine():
    torch.manual_seed(0)
    h = L2NormLinear(8, 6, train_g=False)
    assert not h.last_layer.weight_g.requires_grad and torch.equal(h.last_layer.weight_g, torch.ones(6, 1))
    x = torch.randn(4, 8)
    cos = F.cosine_similarity(x[:, None], h.last_layer.weight_v[None], dim=-1)
    torch.testing.assert_close(h(x), cos, rtol=1e-5, atol=1e-6)
    assert L2NormLinear(8, 6).last_layer.weight_g.requires_grad  # 既定は g も学習する（公開コード）


# ---------------------------------------------------------------------------- 学習器（小さい CA．CPU・float32）


SWEEP_SETS = ("ca.fix_centroid_norm=true", "ca.fix_head_g=true", "query.base=total", "mask.kind=random_squares",
              "mask.mask_ratio=0.5", "mask.block_size=2", "mask.roll=true")


def _cfg(extra=(), files=("ca-d-s12-50m-rope-b256.yaml",)):
    """基準の設定（CA-D-S12-50M-ROPE-B256）を小さくした CA（格子 8 × 8 ではなく，GRID の格子．CPU・float32）．"""
    from pathssl.train.config import load_train_config

    paths = [G.CURRENT_BASE, *[G.CURRENT_BASE.parent / f for f in files]]
    cfg0 = load_train_config(paths)
    over = G.shrink_overrides_current(cfg0) + list(G.CPU_OVERRIDES_CURRENT) + ["ca.sk_groups=1", "ca.n_clusters=32"]
    return load_train_config(paths, overrides=over + list(extra))


def _train(cfg, tmp_path, steps=2):
    with G.cpu_session():  # GPU のある計算機でも CPU で回す（GPU のメモリの記録を 0 にする）
        torch.manual_seed(0)
        tr = make_trainer(cfg, tmp_path)
        for s in range(steps):
            tr.train_step([synthetic(tr, tr.local_batch, seed=100 * s)])
    return tr


def _state(tr) -> dict[str, torch.Tensor]:
    out = {f"student.{k}": v for k, v in tr.student.state_dict().items()}
    out.update({f"teacher.{k}": v for k, v in tr.teacher.state_dict().items()})
    out.update({f"clustering.{k}": v for k, v in tr.algo.clustering.state_dict().items()})
    return out


def test_explicit_defaults_are_bitwise_the_same(tmp_path):
    """既定の値（query.base hidden，C と g を学習）を明示しても，書かないときとビット単位で同じ学習になる．"""
    a = _state(_train(_cfg(), tmp_path))
    b = _state(_train(_cfg(("query.base=hidden", "ca.fix_centroid_norm=false", "ca.fix_head_g=false")), tmp_path))
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_sweep_settings_train_and_fix_lengths(tmp_path):
    """探索の設定（塊の隠し方，予測は全体の 20%，C と g の固定）で学習が回り，g は 1 のまま，C の長さは logit に効かない．"""
    cfg = _cfg(SWEEP_SETS)
    with G.cpu_session():
        torch.manual_seed(0)
        tr = make_trainer(cfg, tmp_path)
        assert tr.algo.query_count(tr.spec.grid ** 2 // 2) == int(tr.spec.grid ** 2 * 0.2)
        g0 = tr.student.predictor.head.last_layer.weight_g.detach().clone()
        v0 = tr.student.predictor.head.last_layer.weight_v.detach().clone()
        c0 = tr.algo.clustering.centroids.detach().clone()
        for s in range(2):
            tr.train_step([synthetic(tr, tr.local_batch, seed=100 * s)])
    head = tr.student.predictor.head.last_layer
    assert torch.equal(head.weight_g, g0) and torch.equal(g0, torch.ones_like(g0))
    assert not torch.equal(head.weight_v, v0) and not torch.equal(tr.algo.clustering.centroids, c0)
    assert tr.algo.clustering.unit_centroids
    # 既定の学習では g が動く
    tr2 = _train(_cfg(), tmp_path)
    assert not torch.equal(tr2.student.predictor.head.last_layer.weight_g, torch.ones_like(g0))


def test_sweep_query_count_stops_trainer(tmp_path):
    with pytest.raises(ValueError, match="超える"):
        make_trainer(_cfg((*SWEEP_SETS[:3], "mask.kind=random_squares", "mask.mask_ratio=0.15", "mask.block_size=2")),
                     tmp_path)


def test_fix_lengths_only_for_ca():
    """C と g の長さの固定は ca の節だけのキー（ijepa の節に書くと設定の読み込みで止まる）．"""
    from pathssl.train.config import load_train_config

    load_train_config([G.CURRENT_BASE], overrides=["ca.fix_head_g=true", "ca.fix_centroid_norm=true"])
    with pytest.raises(ValueError, match="ijepa"):
        load_train_config([G.CURRENT_BASE], overrides=["ssl.method=ijepa", "ijepa.fix_head_g=true"])


# ---------------------------------------------------------------------------- 探索の設定のファイル（configs/train/sweep/）


SWEEP_DIR = G.CURRENT_BASE.parent / "sweep"


def _sweep_files():
    return sorted(SWEEP_DIR.glob("*.yaml"))


# 計画の 163 本（再現と，K × teacher の温度 × 比 × 隠し方 × 割合）の名前．後から足した学習（乱数，温度の独立な格子など）は別に数える
_PLAN_NAME = re.compile(r"^ca-d-s12-50m-(capi|k\d+-t[\d.]+-r[\d.]+-b\d-m\d+)$")
_SEED_NAME = re.compile(r"^(ca-d-s12-50m-k\d+-t[\d.]+-r[\d.]+-b\d-m\d+)-seed(\d)$")
_TEMP_NAME = re.compile(r"^ca-d-s12-50m-k1024-t([\d.]+)-s([\d.]+)-b4-m50$")


def test_sweep_has_163_configs_with_the_plan_grid():
    """組み合わせの 162 本（K × teacher の温度 × 比 × 隠し方 × 割合）と再現 1 本．名前はファイル名と同じ形．"""
    import itertools

    from pathssl.train.config import load_train_config

    files = [f for f in _sweep_files() if _PLAN_NAME.match(f.stem)]
    assert len(files) == 163
    seen = set()
    for f in files:
        cfg = load_train_config([G.CURRENT_BASE, f])
        assert f.stem == cfg["name"].lower()
        ca, o, q, m = cfg["ca"], cfg["optim"], cfg["query"], cfg["mask"]
        # 基準の設定（CA-D-S12-50M-ROPE-B256）と同じ所
        assert (o["batch_size"], o["total_samples"], o["lr"], o["fixed_weight_decay"], o["ema_lr_scale"],
                o["ema_lr_power"]) == (256, 50000000, 2.5e-4, 0.0125, 8.0, 0.015625)
        assert ca["sk_groups"] == 1 and cfg["model"]["drop_path"] == 0.0 and cfg["model"]["pos"] == "rope2d"
        assert cfg["model"]["rope_coords"] == "pixel" and cfg["log"]["probe_extra_every"] == 5000000
        assert cfg["probe_extra"]["mmap"] is True and cfg["log"]["keep_full_every"] is None
        if cfg["name"] == "CA-D-S12-50M-CAPI":
            assert (ca["n_clusters"], ca["temp_teacher"], ca["temp_student"]) == (16384, 0.06, 0.12)
            assert m == {"kind": "inverse_capi", "mask_ratio": 0.65, "roll": True}
            assert (q["count"], q["ratio"], q["base"]) == ("int", 0.05, "hidden") and o["warmup"] == 0.1
            assert not ca["fix_centroid_norm"] and not ca["fix_head_g"] and ca["centroid_wd_scale"] == 0.1
            assert ca["centroid_lr_scale"] == 0.5
            continue
        assert o["warmup"] == 0.15 and ca["fix_centroid_norm"] and ca["fix_head_g"]
        assert ca["centroid_wd_scale"] == 0.0  # C の長さを固定する学習はクラスタリングの weight decay を 0 にする
        assert ca["centroid_lr_scale"] == round(0.5 / math.sqrt(384), 6) == 0.025516  # C と b の学習率は 0.5/√384 倍
        assert (q["select"], q["count"], q["ratio"], q["base"]) == ("first", "int", 0.2, "total")
        assert m["kind"] == "random_squares" and m["roll"] is True
        r = round(ca["temp_student"] / ca["temp_teacher"], 6)
        key = (ca["n_clusters"], ca["temp_teacher"], r, m["block_size"], m["mask_ratio"])
        want = (f"CA-D-S12-50M-K{key[0]}-T{key[1]:g}-R{key[2]:g}-B{key[3]}-M{round(key[4] * 100)}")
        assert cfg["name"] == want
        seen.add(key)
    assert seen == set(itertools.product((256, 1024, 4096), (0.03, 0.06, 0.12), (1, 1.5, 2), (2, 4), (0.35, 0.5, 0.65)))


def _without(cfg: dict, keys: dict[str, tuple[str, ...]]) -> dict:
    """cfg から keys（節 → キー）を除いた写し．"""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items() if k != "config_files"}
    for sec, ks in keys.items():
        for k in ks:
            if sec:
                out[sec].pop(k, None)
            else:
                out.pop(k, None)
    return out


def test_added_seed_and_temperature_configs_differ_only_where_intended():
    """足した 68 本: 乱数の 10 本は写し元と name と seed だけが違い，温度の独立な格子の 58 本は
    CA-D-S12-50M-K1024-T0.03-R2-B4-M50 と name と 2 つの温度だけが違う．"""
    import itertools

    from pathssl.train.config import load_train_config

    files = _sweep_files()
    seeds = [(f, _SEED_NAME.match(f.stem)) for f in files if _SEED_NAME.match(f.stem)]
    temps = [(f, _TEMP_NAME.match(f.stem)) for f in files if _TEMP_NAME.match(f.stem)]
    assert len(seeds) == 10 and len(temps) == 58
    for f, m in seeds:
        cfg = load_train_config([G.CURRENT_BASE, f])
        src = load_train_config([G.CURRENT_BASE, SWEEP_DIR / f"{m.group(1)}.yaml"])
        assert f.stem == cfg["name"].lower() and cfg["seed"] == int(m.group(2)) - 1 and src["seed"] == 0
        assert _without(cfg, {"": ("name", "seed")}) == _without(src, {"": ("name", "seed")})
    src = load_train_config([G.CURRENT_BASE, SWEEP_DIR / "ca-d-s12-50m-k1024-t0.03-r2-b4-m50.yaml"])
    drop = {"": ("name",), "ca": ("temp_teacher", "temp_student")}
    grid = set()
    for f, m in temps:
        cfg = load_train_config([G.CURRENT_BASE, f])
        assert f.stem == cfg["name"].lower() and _without(cfg, drop) == _without(src, drop)
        assert (cfg["ca"]["temp_teacher"], cfg["ca"]["temp_student"]) == (float(m.group(1)), float(m.group(2)))
        grid.add((cfg["ca"]["temp_teacher"], cfg["ca"]["temp_student"]))
    full = set(itertools.product((0.01, 0.0125, 0.015, 0.02, 0.025, 0.03, 0.04, 0.06),
                                 (0.01, 0.015, 0.02, 0.03, 0.045, 0.06, 0.09, 0.12)))
    existing = {(0.03, 0.03), (0.03, 0.045), (0.03, 0.06), (0.06, 0.06), (0.06, 0.09), (0.06, 0.12)}
    assert grid == full - existing


@pytest.mark.parametrize("f", _sweep_files()[::7], ids=lambda p: p.stem)
def test_sweep_configs_pass_the_method_checks(f):
    """設定の検査（CAPI 型の値，predictor の規則，Sinkhorn-Knopp の組）と，予測の数が隠した数以下か（間引いて）．"""
    from pathssl.backbone import spec_from_dict
    from pathssl.methods.capi import CapiMethod
    from pathssl.methods.jepa_parts import check_capi_config
    from pathssl.train.config import load_train_config

    cfg = load_train_config([G.CURRENT_BASE, f])
    spec = spec_from_dict(cfg["model"])
    check_capi_config(cfg, spec)
    m = CapiMethod(types.SimpleNamespace(cfg=cfg, spec=spec))
    m.check_query_count()
    hid = make_masks(*m.mask_kind(), np.random.default_rng(0), 1, spec.grid)["hid"].shape[1]
    assert m.query_count(hid) == (8 if cfg["name"].endswith("-CAPI") else 51)


def test_sweep_clustering_weight_decay_zero(tmp_path):
    """組み合わせの学習（ca.centroid_wd_scale: 0，ca.centroid_lr_scale: 0.025516）では，クラスタリングの C と b に weight decay が
    かからず（ほかはかかる），学習率は本体の 0.025516 倍（C と b は同じ群）．"""
    cfg = _cfg((*SWEEP_SETS, "ca.centroid_wd_scale=0.0", "ca.centroid_lr_scale=0.025516"))
    tr = _train(cfg, tmp_path, steps=4)
    ids = {id(p) for p in tr.algo.clustering.parameters()}
    body = id(next(iter(tr.student.backbone.blocks[0].parameters())))
    seen, lr_c, lr_body = set(), set(), None
    for g, scale in zip(tr.opt.param_groups, tr.lr_scales):
        for p in g["params"]:
            if id(p) in ids:
                seen.add(id(p))
                assert g["weight_decay"] == 0.0 and scale == 0.025516
                lr_c.add(g["lr"])
            if id(p) == body:
                lr_body = g["lr"]
    assert seen == ids and len(lr_c) == 1 and lr_body > 0
    assert lr_c.pop() == pytest.approx(0.025516 * lr_body, rel=1e-6)
    assert any(g["weight_decay"] > 0 for g in tr.opt.param_groups)
    base = _train(_cfg(SWEEP_SETS), tmp_path, steps=1)  # 既定（0.1 倍）ではかかる
    ids = {id(p) for p in base.algo.clustering.parameters()}
    assert all(g["weight_decay"] > 0 for g in base.opt.param_groups if any(id(p) in ids for p in g["params"]))


# ---------------------------------------------------------------------------- C の書き戻し（SwAV の形）


def test_unit_centroids_start_and_stay_unit_length(tmp_path):
    """fix_centroid_norm: 初期化の直後と，数回の更新の後（保存した teacher の状態でも）C の各行の長さが 1．既定では書き戻さない
    （初期化の標準正規のまま長さは約 √dim で，更新で動く）．"""
    oc = OnlineClustering(8, 12, unit_centroids=True)
    torch.testing.assert_close(oc.centroids.norm(dim=-1), torch.ones(12), rtol=0, atol=1e-6)
    tr = _train(_cfg((*SWEEP_SETS, "ca.centroid_wd_scale=0.0")), tmp_path, steps=3)
    c = tr.algo.clustering.centroids.detach()
    torch.testing.assert_close(c.norm(dim=-1), torch.ones(c.shape[0]), rtol=0, atol=1e-5)
    with G.cpu_session():
        tr.save("teacher")
    d = torch.load(max((tr.run_dir / "ckpt").glob("teacher_*.pt")), weights_only=False)
    torch.testing.assert_close(d["clustering"]["centroids"].norm(dim=-1), torch.ones(c.shape[0]), rtol=0, atol=1e-5)
    base = _train(_cfg(), tmp_path, steps=3)
    n = base.algo.clustering.centroids.detach().norm(dim=-1)
    assert (n - 1).abs().min() > 0.1


def test_unit_centroids_renormalize_after_the_optimizer_step(tmp_path, monkeypatch):
    """書き戻しは optimizer の更新の後（更新の直後の C は長さが 1 からずれ，書き戻した後は 1）．"""
    import pathssl.ssl.jepa as J

    seen = []
    orig = J.OnlineClustering.renormalize_

    def spy(self):
        seen.append(float((self.centroids.detach().norm(dim=-1) - 1).abs().max()))
        orig(self)
    monkeypatch.setattr(J.OnlineClustering, "renormalize_", spy)
    _train(_cfg((*SWEEP_SETS, "ca.centroid_wd_scale=0.0")), tmp_path, steps=2)
    # 初期化と 2 回の更新（1 回目は warmup の始めで学習率 0 なのでほぼずれない）
    assert len(seen) == 3 and seen[0] > 0.5 and seen[2] > 1e-6


def _ddp_worker(rank: int, world: int, init: str, out: str) -> None:
    import os

    import numpy as np
    import torch.distributed as dist

    from pathssl.train.__main__ import _trainer_class

    torch.set_num_threads(1)
    torch.cuda.max_memory_allocated = lambda *a, **k: 0
    dist.init_process_group("gloo", init_method=f"file://{init}", rank=rank, world_size=world)
    import tempfile as T

    with T.TemporaryDirectory() as tmp:
        cfg = _cfg((*SWEEP_SETS, "ca.centroid_wd_scale=0.0", "optim.batch_size=16"))
        tr = _trainer_class(cfg)(cfg, Path(tmp) / f"r{rank}", torch.device("cpu"), rank, world)
        tr._lookups = {k: torch.zeros(1, dtype=torch.long) for k in ("project", "organ", "institution")}
        tr.n_groups = {"project": 1, "organ": 1, "institution": 1, "mag": 4}
        tr.rec.add = lambda k, v: None
        tr.rec.add_table = lambda k, v: None
        for step in range(2):
            b = tr.synthetic_batch(tr.local_batch, torch.Generator().manual_seed(100 * step + rank),
                                   np.random.default_rng(100 * step + rank))
            b["worker"], b["state"] = 0, {}
            tr.train_step([b])
        torch.save(tr.algo.clustering.state_dict(), os.path.join(out, f"r{rank}.pt"))
    dist.destroy_process_group()


@pytest.mark.dist
def test_unit_centroids_same_on_every_rank(tmp_path):
    """データ並列（2 プロセス，gloo）で画像が違っても，書き戻した C は全 GPU で同じ値で，各行の長さが 1．"""
    import torch.multiprocessing as mp

    mp.spawn(_ddp_worker, args=(2, str(tmp_path / "init"), str(tmp_path)), nprocs=2)
    a, b = (torch.load(tmp_path / f"r{r}.pt") for r in range(2))
    assert torch.equal(a["centroids"], b["centroids"]) and torch.equal(a["bias"], b["bias"])
    torch.testing.assert_close(a["centroids"].norm(dim=-1), torch.ones(a["centroids"].shape[0]), rtol=0, atol=1e-5)
