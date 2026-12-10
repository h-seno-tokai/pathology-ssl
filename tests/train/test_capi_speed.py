"""CAPI 型の学習（CA）のクラスタリングの速い計算の試験: bfloat16 の logit と Sinkhorn-Knopp（``jepa.cluster_dtype``）と，
torch.compile による融合（``jepa.compile_clustering``）．

基準は既定の計算（logit と Sinkhorn-Knopp を float32，重心の損失の勾配は autograd）．速い計算の式は float32 なら基準と
丸めの差だけで一致し，bfloat16 では CAPI の公開コードと同じ精度（logit の行列の積の出力が bfloat16）の差になる．
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from pathssl.ssl import OnlineClustering, cluster_prediction_loss, position_groups
from pathssl.ssl.jepa import sinkhorn_knopp
from pathssl.ssl.losses import soft_cross_entropy
from tests.support.trainers import load_cfg, make_trainer, patch_jepa, synthetic

REPO = Path(__file__).resolve().parents[2]
DEV = torch.device("cuda", 0)


def _clustering(dim=8, k=12, iters=3, dtype=torch.float32, compile=False, device="cpu"):
    torch.manual_seed(0)
    oc = OnlineClustering(dim, k, sinkhorn_iters=iters, dtype=dtype, compile=compile)
    with torch.no_grad():
        oc.bias.copy_(torch.randn(k))
    return oc.to(device)


def _grads(oc):
    return [p.grad.clone() for p in oc.parameters()]


def _run(oc, tokens, groups, query, stats=False, seed=3):
    oc.zero_grad(set_to_none=True)
    gen = torch.Generator(device=tokens.device).manual_seed(seed)
    res = oc.assign_grouped(tokens, groups, query, stats=stats, generator=gen)
    return res, _grads(oc)


def _tv(a, b):
    """トークンごとの全変動距離 (1/2) Σ_k |a − b|．"""
    return 0.5 * (a.float() - b.float()).abs().sum(-1)


def _rel(a, b):
    return float((a - b).norm() / b.norm())


# ---------------------------------------------------------------------------- 式（float32．CPU）


def test_float32_fast_path_matches_default(monkeypatch):
    """速い計算の式（Sinkhorn の最後の正規化を後回しにし，勾配を式から作る）を float32 で使うと，既定の計算と同じ割り当て，
    損失，勾配，位置の情報量になる（組ごとの計算．位置ごと・組 3 つ・組 1 つ）．式だけを比べるので，CPU でコンパイルせずに
    コンパイルするときと同じ呼び方（交差エントロピーを行で分けない）にする．"""
    import pathssl.ssl.jepa as J

    monkeypatch.setattr(J, "_cluster_group_compiled", lambda: J._cluster_group)
    b, n = 20, 12
    tokens = torch.randn(b, n, 8)
    query = torch.stack([torch.randperm(n)[:5] for _ in range(b)])
    for n_groups in (n, 3, 1):
        groups = position_groups(n, n_groups, torch.Generator().manual_seed(1))
        ref, g_ref = _run(_clustering(), tokens, groups, query, stats=True)
        oc = _clustering(compile=True)
        got, g_got = _run(oc, tokens, groups, query, stats=True)
        assert got["targets"].dtype == torch.float32
        torch.testing.assert_close(got["targets"], ref["targets"], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(got["loss"], ref["loss"], rtol=1e-5, atol=1e-6)
        for a, r in zip(g_got, g_ref):
            torch.testing.assert_close(a, r, rtol=1e-4, atol=1e-6)
        for key in ("pos_mi", "pos_mi_shuffled"):
            torch.testing.assert_close(got[key], ref[key], rtol=1e-5, atol=1e-7)
        assert got["clusters_used"] == ref["clusters_used"]


def test_sinkhorn_knopp_matches_method():
    """``sinkhorn_knopp``（float32）が既定の ``OnlineClustering.sinkhorn``（位置ごとの次元を 1 つにした形）と同じ．
    最後の正規化を省いたものを行の和で割ると同じになる．"""
    oc = _clustering()
    logits = 2.0 * torch.randn(40, 12)
    ref = oc.sinkhorn(logits.reshape(40, 1, 12)).reshape(40, 12)
    torch.testing.assert_close(sinkhorn_knopp(logits / oc.temp_teacher, 3), ref)
    s = sinkhorn_knopp(logits / oc.temp_teacher, 3, last_row=False)
    torch.testing.assert_close(s / s.sum(-1, keepdim=True), ref)
    for iters in (0, 1):
        oc.sinkhorn_iters = iters
        ref = oc.sinkhorn(logits.reshape(40, 1, 12)).reshape(40, 12)
        torch.testing.assert_close(sinkhorn_knopp(logits / oc.temp_teacher, iters), ref)
        s = sinkhorn_knopp(logits / oc.temp_teacher, iters, last_row=False)
        torch.testing.assert_close(s / s.sum(-1, keepdim=True), ref)


def test_bf16_sinkhorn_does_not_overflow():
    """bfloat16 の Sinkhorn-Knopp は CAPI と同じく，クラスタごとの最大を引いて 50 を足してから exp をとるので，
    極端に大きい logit や，1 つだけ飛び抜けたトークン・クラスタがあっても溢れず，NaN を出さない．"""
    torch.manual_seed(0)
    cases = {
        "大きい logit": 3000.0 * torch.randn(64, 16),
        "飛び抜けたトークン": torch.cat([torch.randn(63, 16), torch.full((1, 16), 1e4)]),
        "飛び抜けたクラスタ": torch.cat([torch.randn(64, 15), torch.full((64, 1), -1e4)], 1),
        "すべて同じ": torch.full((64, 16), 7.0),
    }
    for name, x in cases.items():
        q = sinkhorn_knopp(x.bfloat16(), 3)
        assert q.dtype == torch.bfloat16
        assert torch.isfinite(q).all() and (q >= 0).all(), name
        rows = q.float().sum(-1)
        # 行は和が 1（bfloat16 の丸め）．どのクラスタでも最大のトークンより（温度で割った値で）約 137 小さいトークンは
        # exp が 0 に潰れて行の和が 0 になる（割り当てなし）．float32 でも同じで，潰れるトークンも float32 とほぼ同じ
        assert ((rows - 1).abs() < 2e-2).logical_or(rows == 0).all(), name
        rows32 = sinkhorn_knopp(x.float(), 3).sum(-1)
        assert ((rows > 0) == (rows32 > 0)).float().mean() >= 0.95, name


# ---------------------------------------------------------------------------- bfloat16 と float32（GPU．実寸に近い大きさ）


def _realistic(regime: str, m=256, n=56, d=384, k=4096, seed=0):
    """random: 初期値と同じ標準正規の C とばらばらのトークン（|logit| ≲ 5）．
    trained: 学習が進んだ状態の近似．トークンが重心の方向の周りにまとまり，|logit| が 25 程度まで広がる．"""
    g = torch.Generator(device=DEV).manual_seed(seed)
    oc = OnlineClustering(d, k, 0.06, 0.12, 3).to(DEV)
    with torch.no_grad():
        oc.centroids.copy_(torch.randn(k, d, generator=g, device=DEV))
        oc.bias.copy_(0.1 * torch.randn(k, generator=g, device=DEV))
    if regime == "random":
        tokens = torch.randn(m, n, d, generator=g, device=DEV)
    else:
        idx = torch.randint(0, k, (m, n), generator=g, device=DEV)
        tokens = F.normalize(oc.centroids.detach(), dim=-1)[idx] * 3 + 0.15 * torch.randn(m, n, d, generator=g, device=DEV)
        with torch.no_grad():
            oc.centroids.mul_(1.5)
    groups = position_groups(n, 2, torch.Generator().manual_seed(seed))  # 1 組 m × 28 トークン（実寸と同じ位置の数）
    query = torch.stack([torch.randperm(n, generator=torch.Generator().manual_seed(i))[:4] for i in range(m)]).to(DEV)
    return oc, tokens.bfloat16(), groups, query


@pytest.mark.gpu
@pytest.mark.parametrize("regime", ["random", "trained"])
@pytest.mark.parametrize("compile", [False, True])
def test_bf16_assignments_close_to_float32(regime, compile):
    """bfloat16 の割り当てが float32 の割り当てに近い．閾値は実測（RTX A6000，torch 2.14）に余裕を持たせた値:
    1,024 枚・196 位置・7 組・K 16384 の実寸の実測は，argmax の一致 0.976〜0.983，トークンごとの全変動距離の平均 0.017〜0.022，
    重心の損失の相対差 0.5% 以下，C の勾配の相対差 0.04〜0.09（random は小さく，trained は大きい）．
    この試験の大きさ（256 枚・56 位置・2 組・K 4096）の実測: argmax の一致 0.979〜0.983，全変動距離の平均 0.012〜0.019，
    その 99% 点 0.05〜0.26，損失の相対差 0.7% 以下，C の勾配 0.03〜0.10，b の勾配 0.014〜0.063，位置の情報量の差 4e-4 以下．
    差の大半は logit の行列の積の出力を bfloat16 に丸めること（CAPI の公開コードと同じ）による: logit / 0.06 の刻みが
    |logit| 8〜16 で 0.5 に当たり，指数で ±25% ほど動く．"""
    oc, tokens, groups, query = _realistic(regime)
    ref, g_ref = _run(oc, tokens, groups, query, stats=True)
    oc.dtype, oc.compile = torch.bfloat16, compile
    got, g_got = _run(oc, tokens, groups, query, stats=True)
    a, b = ref["targets"], got["targets"]
    assert b.dtype == torch.bfloat16 and torch.isfinite(b).all()
    assert (a.argmax(-1) == b.argmax(-1)).float().mean() > 0.95
    tv = _tv(a, b)
    assert tv.mean() < 0.04 and tv.flatten().quantile(0.99) < 0.5
    assert abs(float(got["loss"] / ref["loss"]) - 1) < 0.02
    assert _rel(g_got[0], g_ref[0]) < 0.2 and _rel(g_got[1], g_ref[1]) < 0.15
    # 位置の崩壊の見張りも同じ値になる（割り当ての差は位置によらない）
    assert abs(float(got["pos_mi"] - ref["pos_mi"])) < 2e-3 and abs(float(got["pos_mi_shuffled"] - ref["pos_mi_shuffled"])) < 2e-3
    assert abs(int(got["clusters_used"]) - int(ref["clusters_used"])) <= 0.02 * int(ref["clusters_used"])


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [30.0, 300.0])
def test_bf16_extreme_logits_are_finite(scale):
    """重心のノルムが大きく（|logit| が数百〜数千），極端なトークンを含むバッチでも，割り当て・損失・勾配が有限．"""
    oc, tokens, groups, query = _realistic("random", m=64, k=1024)
    with torch.no_grad():
        oc.centroids.mul_(scale / 20)
        tokens[0, :] = 1e4  # 飛び抜けたトークン（向きは同じ）
        tokens[1, :, :2] = -1e4
    for compile in (False, True):
        oc.dtype, oc.compile = torch.bfloat16, compile
        res, grads = _run(oc, tokens, groups, query, stats=True)
        assert torch.isfinite(res["targets"]).all() and torch.isfinite(res["loss"])
        assert all(torch.isfinite(g).all() for g in grads)
        assert all(torch.isfinite(res[k]) for k in ("pos_mi", "pos_mi_shuffled"))


# ---------------------------------------------------------------------------- コンパイルあり・なし（GPU）


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_compiled_matches_eager(dtype, monkeypatch):
    """同じ精度なら，コンパイルあり・なしで割り当て，損失，勾配がほぼ同じ．float32 は丸めの差だけ．bfloat16 では，
    コンパイルすると途中の値（logit / 温度など）を bfloat16 に丸めずに融合するので，bfloat16 の刻み程度に違う．"""
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    oc, tokens, groups, query = _realistic("trained", m=128, k=2048)
    out = {}
    for compile in (False, True):
        oc.dtype, oc.compile = dtype, compile
        out[compile] = _run(oc, tokens, groups, query, stats=True)
    (a, ga), (b, gb) = out[False], out[True]
    if dtype == torch.float32:
        torch.testing.assert_close(b["targets"], a["targets"], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(b["loss"], a["loss"], rtol=1e-5, atol=1e-6)
        for x, y in zip(gb, ga):
            torch.testing.assert_close(x, y, rtol=1e-3, atol=1e-5)
    else:
        assert (a["targets"].argmax(-1) == b["targets"].argmax(-1)).float().mean() > 0.97
        assert _tv(a["targets"], b["targets"]).mean() < 0.03
        # 実測: argmax の一致 0.994，全変動距離の平均 0.013，損失 0.6%，C の勾配 0.067，b の勾配 0.042
        assert abs(float(b["loss"] / a["loss"]) - 1) < 0.015
        assert _rel(gb[0], ga[0]) < 0.15 and _rel(gb[1], ga[1]) < 0.1
    torch.testing.assert_close(b["pos_mi"], a["pos_mi"], rtol=0, atol=2e-3)


@pytest.mark.gpu
def test_compiled_prediction_loss_matches_eager():
    """予測の損失の交差エントロピーは，コンパイルあり・なしで同じ値と勾配（同じ式，float32 で計算）．"""
    torch.manual_seed(0)
    logits = (5 * torch.randn(3, 7, 2048, device=DEV)).bfloat16().requires_grad_()
    t = torch.softmax(torch.randn(3, 7, 2048, device=DEV) * 4, -1).bfloat16()
    out = {}
    for compiled in (False, True):
        logits.grad = None
        loss = cluster_prediction_loss(logits, t, 0.12, compiled=compiled)
        (loss * torch.arange(1, 4, device=DEV)).sum().backward()
        out[compiled] = (loss.detach(), logits.grad.clone())
    assert out[True][0].dtype == torch.float32
    torch.testing.assert_close(out[True][0], out[False][0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out[True][1].float(), out[False][1].float(), rtol=1e-2, atol=1e-3)  # 勾配は bfloat16 に丸める
    ref = soft_cross_entropy(logits.detach().float().reshape(-1, 2048), t.float().reshape(-1, 2048), 0.12)
    torch.testing.assert_close(out[True][0], ref.view(3, 7).mean(1), rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
def test_compile_once_for_all_groups_and_steps():
    """組ごとの形が同じなので，コンパイルは最初の 1 回だけで，組を変えても，次の更新（組分けと画像が違う）でもやり直さない．"""
    import torch._dynamo as dynamo
    from torch._dynamo.utils import counters

    dynamo.reset()
    oc, tokens, groups, query = _realistic("random", m=64, n=56, k=1024)
    oc.dtype, oc.compile = torch.bfloat16, True
    groups = position_groups(56, 4, torch.Generator().manual_seed(0))  # 4 組
    before = counters["stats"]["unique_graphs"]
    _run(oc, tokens, groups, query)
    assert counters["stats"]["unique_graphs"] - before == 1
    with dynamo.config.patch(error_on_recompile=True):
        for seed in (1, 2):
            g2 = position_groups(56, 4, torch.Generator().manual_seed(seed))
            _run(oc, torch.randn_like(tokens), g2, query.roll(seed, 0), stats=True)
    assert counters["stats"]["unique_graphs"] - before == 1


# ---------------------------------------------------------------------------- データ並列（2 プロセス）


def _dp_worker(rank: int, world: int, path: str, tokens, query, groups, out_dir: str, dtype: str, compile: bool,
               device: str):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=world)
    oc = _clustering(dim=tokens.shape[-1], k=64, dtype=getattr(torch, dtype), compile=compile, device=device)
    b = tokens.shape[0] // world
    sl = slice(rank * b, (rank + 1) * b)
    res, grads = _run(oc, tokens[sl].to(device), groups, query[sl].to(device), stats=True, seed=rank)
    torch.save({"targets": res["targets"].cpu(), "grads": [g.cpu() for g in grads], "pos_mi": res["pos_mi"].cpu(),
                "loss": res["loss"].cpu()}, os.path.join(out_dir, f"r{rank}.pt"))
    dist.destroy_process_group()


def _dp_case(tmp_path, dtype: str, compile: bool, device: str):
    import torch.multiprocessing as mp

    torch.manual_seed(0)
    b, n = 32, 12
    tokens = torch.randn(b, n, 16).bfloat16()
    query = torch.stack([torch.randperm(n)[:4] for _ in range(b)])
    groups = position_groups(n, 3, torch.Generator().manual_seed(2))
    mp.spawn(_dp_worker, args=(2, str(tmp_path / "init"), tokens, query, groups, str(tmp_path), dtype, compile, device),
             nprocs=2)
    oc = _clustering(dim=16, k=64, dtype=getattr(torch, dtype), compile=compile, device=device)
    ref, g_ref = _run(oc, tokens.to(device), groups, query.to(device), stats=True)
    got = [torch.load(tmp_path / f"r{r}.pt") for r in range(2)]
    return ref, [g.cpu() for g in g_ref], got


@pytest.mark.dist
def test_data_parallel_bf16_matches_single_process(tmp_path):
    """データ並列（2 プロセス）で半分ずつ持っても，bfloat16 の組ごとの Sinkhorn-Knopp は全画像を 1 か所で処理したときに
    近い．最大と和は CAPI と同じく bfloat16 のまま全プロセスで集める（和は 2 つの部分和を bfloat16 で足すので，
    1 か所で足した場合と bfloat16 の刻みだけ違う）．"""
    ref, g_ref, got = _dp_case(tmp_path, "bfloat16", False, "cpu")
    t = torch.cat([g["targets"] for g in got])
    assert t.dtype == torch.bfloat16
    torch.testing.assert_close(t.float(), ref["targets"].float(), rtol=0.05, atol=0.01)
    torch.testing.assert_close((got[0]["loss"] + got[1]["loss"]) / 2, ref["loss"], rtol=1e-3, atol=1e-4)
    for i, r in enumerate(g_ref):
        torch.testing.assert_close((got[0]["grads"][i] + got[1]["grads"][i]) / 2, r, rtol=0.05, atol=2e-3)
    torch.testing.assert_close(got[0]["pos_mi"], ref["pos_mi"].cpu(), rtol=0, atol=2e-3)


@pytest.mark.dist
@pytest.mark.gpu
def test_data_parallel_compiled_matches_single_process(tmp_path):
    """コンパイルしたグラフの中の全プロセスの最大と和（関数の形の通信）が，1 か所で処理したときと同じ結果を出す
    （2 プロセスとも同じ GPU で gloo）．float32 では丸めの差だけ．"""
    ref, g_ref, got = _dp_case(tmp_path, "float32", True, "cuda:0")
    torch.testing.assert_close(torch.cat([g["targets"] for g in got]), ref["targets"].cpu(), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close((got[0]["loss"] + got[1]["loss"]) / 2, ref["loss"].cpu(), rtol=1e-5, atol=1e-6)
    for i, r in enumerate(g_ref):
        torch.testing.assert_close((got[0]["grads"][i] + got[1]["grads"][i]) / 2, r, rtol=1e-3, atol=1e-5)
    torch.testing.assert_close(got[0]["pos_mi"], ref["pos_mi"].cpu(), rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------- 学習の 1 回の更新（GPU）


FAST = ["ca.cluster_dtype=bfloat16", "ca.compile_clustering=true"]


def _fixed_view(img, spec, g, color=True):
    x = img[:, :, 84:308, 84:308].float().div(255.0).sub(0.5)
    return x, x


def _trainer(tmp_path: Path, accum: int, extra=()):
    cfg = load_cfg("ca-d-s12-227m.yaml", overrides=[
        "optim.batch_size=8", f"optim.accum_steps={accum}", "optim.compile=false", "ca.n_clusters=64",
        "optim.warmup=0", "ssl.moe_aux_weight=0.0", *extra])
    return make_trainer(cfg, tmp_path, DEV)


def _batch(tr, n: int, seed=0):
    return synthetic(tr, n, seed)


@pytest.mark.gpu
def test_trainer_builds_fast_clustering_and_does_not_recompile(monkeypatch, tmp_path):
    """設定のとおりに速い計算を組み，2 回目の更新ではコンパイルをやり直さない．位置の崩壊の記録も有限の値を出す．"""
    import torch._dynamo as dynamo

    import pathssl.train.jepa as J

    patch_jepa(monkeypatch, "single_view", _fixed_view)
    tr = _trainer(tmp_path, 1, FAST)
    assert tr.algo.clustering.dtype == torch.bfloat16 and tr.algo.clustering.compile
    added = {}
    tr.rec.add = lambda k, v: added.__setitem__(k, v)
    tr.rec.add_table = lambda k, v: None
    tr.scalar_every = 1
    tr.train_step([_batch(tr, 8, 0)])
    with dynamo.config.patch(error_on_recompile=True):
        tr.train_step([_batch(tr, 8, 1)])
    for k in ("collapse/pos_mi", "collapse/pos_mi_shuffled", "collapse/pos_mi_excess", "collapse/clusters_used",
              "loss/centroid", "loss/jepa"):
        assert k in added and torch.isfinite(torch.as_tensor(added[k])).all(), k
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in tr.algo.clustering.parameters())


@pytest.mark.gpu
def test_position_information_does_not_change_fast_training(monkeypatch, tmp_path):
    """速い計算でも，位置の崩壊の指標を測る回と測らない回で割り当てと重心の損失が同じ（測っても学習を変えない）．"""
    import pathssl.train.jepa as J

    patch_jepa(monkeypatch, "single_view", _fixed_view)
    seen = {}
    orig = OnlineClustering.assign_grouped

    def spy(self, tokens, groups, query, stats=False, generator=None):
        res = orig(self, tokens, groups, query, stats, generator)
        seen.setdefault(stats, []).append((res["targets"].clone(), res["loss"].clone(),
                                           [p.grad.clone() for p in self.parameters()]))
        return res

    monkeypatch.setattr(OnlineClustering, "assign_grouped", spy)
    for every in (1, 10 ** 9):
        torch.manual_seed(0)
        tr = _trainer(tmp_path, 1, FAST)
        tr.scalar_every = every
        tr.train_step([_batch(tr, 8, 0)])
    (ta, la, ga), (tb, lb, gb) = seen[True][0], seen[False][0]
    assert torch.equal(ta, tb) and torch.equal(la, lb)
    assert all(torch.equal(x, y) for x, y in zip(ga, gb))


@pytest.mark.gpu
@pytest.mark.parametrize("fast", [False, True])
def test_accumulated_update_matches_full_batch_fast(monkeypatch, tmp_path, fast):
    """bfloat16 とコンパイルでも，4 枚 × 2 回の蓄積と 8 枚を 1 回とで，割り当て，損失，勾配が一致する
    （test_capi_faithful の float32 の試験と同じ作り．teacher を先に全画像に通すので，クラスタリングの入力は同じ）．
    teacher の出力は枚数で丸めが変わりうるので，bfloat16 では割り当てを bfloat16 の刻み，勾配を 1% で比べる．"""
    import contextlib

    import pathssl.train.jepa as J

    patch_jepa(monkeypatch, "single_view", _fixed_view)
    monkeypatch.setattr(torch, "autocast", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    extra = FAST if fast else ["ca.cluster_dtype=float32", "ca.compile_clustering=false"]
    seen: dict[str, list] = {"a": [], "b": []}
    orig = OnlineClustering.assign_grouped

    def spy(key):
        def f(self, tokens, groups, query, stats=False, generator=None):
            res = orig(self, tokens, groups, query, stats, generator)
            seen[key].append((groups.clone(), res["targets"].clone(), res["loss"].clone()))
            return res
        return f

    def grads(tr, out):
        step = tr.opt.step

        def f():
            out.update({n: p.grad.detach().clone() for n, p in list(tr.student.named_parameters()) +
                        [(f"clustering.{n}", p) for n, p in tr.algo.clustering.named_parameters()] if p.grad is not None})
            step()
        tr.opt.step = f

    a, b = (_trainer(tmp_path, k, [*extra, "optim.eps=1.0e-4"]) for k in (1, 2))
    full = _batch(a, 8)
    g_a, g_b = {}, {}
    grads(a, g_a)
    grads(b, g_b)
    monkeypatch.setattr(OnlineClustering, "assign_grouped", spy("a"))
    a.train_step([full])
    monkeypatch.setattr(OnlineClustering, "assign_grouped", spy("b"))
    parts = [{k: (v.chunk(2)[i] if isinstance(v, torch.Tensor) and v.ndim and v.shape[0] == 8 else v)
              for k, v in full.items()} for i in range(2)]
    b.train_step(parts)
    (ga, ta, la), (gb, tb, lb) = seen["a"][0], seen["b"][0]
    assert torch.equal(ga, gb)
    if fast:
        assert ta.dtype == torch.bfloat16
        torch.testing.assert_close(ta.float(), tb.float(), rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(la, lb, rtol=1e-4, atol=1e-6)
        tol = 1e-2
    else:
        torch.testing.assert_close(ta, tb, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(la, lb, rtol=1e-5, atol=1e-6)
        tol = 1e-4
    assert g_a.keys() == g_b.keys() and any(k.startswith("clustering.") for k in g_a)
    for k in g_a:
        assert (g_a[k] - g_b[k]).norm() <= tol * g_a[k].norm() + 1e-9, k
