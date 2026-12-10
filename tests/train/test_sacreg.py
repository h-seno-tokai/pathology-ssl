"""SACReg（λ-JEPA の backbone の項）の試験: 最適解での値，射影，データ並列で集めたときの勾配，CAPI 型の学習への組み込み．"""
from __future__ import annotations

import math
import os
from pathlib import Path

import pytest
import torch

from pathssl.ssl import gather_rows, random_slice, sacreg_loss
from tests.support.trainers import build_trainer, make_trainer, patch_jepa, synthetic

REPO = Path(__file__).resolve().parents[2]


def _whitened(b: int, d: int, seed: int = 0) -> torch.Tensor:
    """平均 0，共分散（1/b で割る）がちょうど単位行列の (b, d)．"""
    z = torch.randn(b, d, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    z = z - z.mean(0)
    evals, evecs = torch.linalg.eigh(z.T @ z / b)
    return z @ evecs @ torch.diag(evals.rsqrt()) @ evecs.T


def test_random_slice_is_orthonormal_and_seeded():
    u = random_slice(384, 128, 7)
    assert u.shape == (384, 128) and u.dtype == torch.float32
    torch.testing.assert_close(u.T @ u, torch.eye(128), atol=1e-5, rtol=0)
    assert torch.equal(u, random_slice(384, 128, 7)) and not torch.equal(u, random_slice(384, 128, 8))
    with pytest.raises(ValueError):
        random_slice(8, 9, 0)


def test_zero_at_optimum():
    """射影した表現が μ = 0，Σ = I なら，ε = 0 で 0，ε > 0 で −log(1 + ε)/2．"""
    d, dp, b = 24, 8, 64
    u = random_slice(d, dp, 0)
    z = _whitened(b, dp).float()
    h = z @ u.T  # Uᵀh = z（U の列は正規直交）
    assert abs(sacreg_loss(h, u, eps=0.0).item()) < 1e-5
    assert sacreg_loss(h, u, eps=1e-4).item() == pytest.approx(-math.log1p(1e-4) / 2, abs=1e-5)


def test_positive_away_from_optimum_and_penalizes_mean_and_collapse():
    d, dp, b = 24, 8, 64
    u = random_slice(d, dp, 0)
    h = _whitened(b, dp).float() @ u.T
    base = sacreg_loss(h, u, eps=0.0).item()
    shift = torch.randn(d)
    assert sacreg_loss(h + shift, u, eps=0.0).item() > base + 1e-3  # 共通の成分（平均）を罰する
    assert sacreg_loss(0.1 * h, u, eps=1e-4).item() > base + 1e-3  # 縮んだ表現（log det）を罰する
    assert sacreg_loss(3.0 * h, u, eps=1e-4).item() > base + 1e-3  # 広がりすぎ（tr）を罰する
    # 全部同じ表現（完全な潰れ）でも ε で有限
    same = torch.ones(b, 1) * torch.randn(1, d)
    v = sacreg_loss(same.requires_grad_(), u, eps=1e-4)
    v.backward()
    assert torch.isfinite(v) and torch.isfinite(same.grad).all()


def test_float32_under_autocast():
    u = random_slice(16, 4, 0)
    h = torch.randn(32, 16).bfloat16()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        v = sacreg_loss(h, u)
    assert v.dtype == torch.float32
    torch.testing.assert_close(v, sacreg_loss(h.float(), u))


def _dp_worker(rank: int, world: int, path: str, x, w0, u, out_dir: str):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=world)
    b = x.shape[0] // world
    w = w0.clone().requires_grad_()
    xs = x[rank * b:(rank + 1) * b].clone().requires_grad_()
    h = xs @ w
    v = sacreg_loss(gather_rows(h), u, eps=1e-4)
    v.backward()
    # データ並列は共有の重みの勾配を GPU の間で平均する
    g = w.grad.clone()
    dist.all_reduce(g)
    torch.save({"value": v.detach(), "w_grad": g / world, "x_grad": xs.grad}, os.path.join(out_dir, f"r{rank}.pt"))
    dist.destroy_process_group()


@pytest.mark.dist
def test_data_parallel_gradient_matches_single_process(tmp_path):
    """2 プロセスで半分ずつ持ち，表現を勾配つきで集めて計算すると，値と（GPU の間で平均した）重みの勾配が，全部を
    1 プロセスで計算したときと一致する．"""
    import torch.multiprocessing as mp

    torch.manual_seed(0)
    b, d_in, d, dp = 16, 6, 12, 4
    x = torch.randn(b, d_in)
    w0 = torch.randn(d_in, d)
    u = random_slice(d, dp, 3)
    mp.spawn(_dp_worker, args=(2, str(tmp_path / "init"), x, w0, u, str(tmp_path)), nprocs=2)
    w = w0.clone().requires_grad_()
    xf = x.clone().requires_grad_()
    v = sacreg_loss(xf @ w, u, eps=1e-4)
    v.backward()
    got = [torch.load(tmp_path / f"r{r}.pt") for r in range(2)]
    for g in got:
        torch.testing.assert_close(g["value"], v.detach())
        torch.testing.assert_close(g["w_grad"], w.grad)
    # 入力の勾配: 各プロセスは全プロセスの損失（同じ値）の和の勾配を受け取るので，プロセスの数で割ると 1 プロセスの値
    torch.testing.assert_close(torch.cat([g["x_grad"] for g in got]) / 2, xf.grad)


# ---------------------------------------------------------------------------- 学習への組み込み


def _load(*files: str, overrides=()):
    from tests.support.trainers import load_cfg

    return load_cfg(*files, overrides=overrides)


def test_sacreg_only_for_capi(tmp_path):

    cfg = _load("ij-d12.yaml", overrides=["reg.sac.weight=0.3", "optim.batch_size=8", "optim.compile=false"])
    with pytest.raises(ValueError, match="CAPI 型だけ"):
        build_trainer(cfg, tmp_path, torch.device("cpu"))


def _fixed_view(img, spec, g, color=True):
    x = img[:, :, 84:308, 84:308].float().div(255.0).sub(0.5)
    return x, x


def _trainer(tmp_path: Path, extra=()):
    cfg = _load("ca-d-s12-227m-sac.yaml", overrides=[
        "optim.batch_size=8", "optim.compile=false", "ca.n_clusters=64", "optim.warmup=0",
        "ca.cluster_dtype=float32", "ca.compile_clustering=false", *extra])
    dev = torch.device("cuda", 0)
    return make_trainer(cfg, tmp_path, dev)


def _batch(tr, n: int):
    return synthetic(tr, n, 0)


@pytest.mark.gpu
def test_capi_step_adds_sacreg_and_logs(monkeypatch, tmp_path):
    """capi の 1 回の更新に β_h × R が入り，R，β_h × R，別の画像どうしの cos，h の RankMe を記録する．
    SACReg を 0 にした学習との損失の差は β_h × R（同じ乱数なので CAPI の損失は同じ）．"""

    patch_jepa(monkeypatch, "single_view", _fixed_view)
    logs = []
    for w in (0.5, 0.0):
        tr = _trainer(tmp_path, [f"reg.sac.weight={w}"])
        added = {}
        tr.rec.add = lambda k, v, added=added: added.__setitem__(k, v)
        tr.rec.add_table = lambda k, v: None
        tr.scalar_every = 1
        tr.train_step([_batch(tr, 8)])
        logs.append(added)
    on, off = logs
    for k in ("loss/sacreg", "loss/sacreg_weighted", "collapse/cross_image_cos"):
        assert k in on and torch.isfinite(torch.as_tensor(on[k])).all(), k
    assert "loss/sacreg" not in off and "collapse/cross_image_cos" in off
    assert not any("rankme" in k for k in (*on, *off))  # ミニバッチの RankMe は記録しない
    torch.testing.assert_close(torch.as_tensor(on["loss/sacreg_weighted"]), 0.5 * torch.as_tensor(on["loss/sacreg"]))
    torch.testing.assert_close(torch.as_tensor(on["loss/jepa"]), torch.as_tensor(off["loss/jepa"]))
    torch.testing.assert_close(torch.as_tensor(on["loss/total"]) - torch.as_tensor(off["loss/total"]),
                               torch.as_tensor(on["loss/sacreg_weighted"]), rtol=1e-4, atol=1e-5)
    assert -1.0 <= float(on["collapse/cross_image_cos"]) <= 1.0


# ---------------------------------------------------------------------------- sac_mode token


def _sampler(t: int, seed: int = 0, rank: int = 0):
    """SACReg の sac_mode token の標本の選び方（学習器を作らずに呼ぶ）．"""
    from pathssl.methods.regularizers.sac import SACReg

    sac = SACReg(0.1, 8, 1e-4, "token", t, [])
    return lambda tokens, micro_id: sac.token_samples(tokens, seed, rank, micro_id)


def test_token_samples_shape_seed_and_gradient():
    """画像ごとに見せたトークンから min(t, K) 個を選ぶ（同じ画像の中の重複なし）．同じ種なら同じ選び方，回が違えば別．
    勾配は選んだトークンにだけ流れる．"""
    b, k, d = 5, 12, 8
    tok = torch.randn(b, k, d, dtype=torch.bfloat16).requires_grad_()
    f = _sampler(4)
    s = f(tok, 3)
    assert s.shape == (b * 4, d) and s.dtype == torch.float32
    torch.testing.assert_close(s, f(tok, 3))
    assert not torch.equal(s, f(tok, 4))
    rows = s.detach().view(b, 4, d)
    for i in range(b):  # 選んだ行は，その画像の互いに異なるトークン
        hit = (rows[i][:, None] == tok.detach().float()[i][None]).all(-1)
        assert (hit.sum(1) == 1).all() and len(set(hit.float().argmax(1).tolist())) == 4
    s.sum().backward()
    assert int((tok.grad.float().abs().sum(-1) > 0).sum()) == b * 4
    assert _sampler(99)(tok, 0).shape == (b * k, d)  # t が K より大きければ全部


def test_token_mode_zero_at_optimum():
    """全トークンを選ぶとき，射影したトークンの集合が μ = 0，Σ = I なら R = 0（並べ替えによらない）．"""
    b, k, d, dp = 8, 8, 24, 8
    u = random_slice(d, dp, 0)
    tok = (_whitened(b * k, dp).float() @ u.T).view(b, k, d)
    s = _sampler(k)(tok, 0)
    assert abs(sacreg_loss(s, u, eps=0.0).item()) < 1e-5


def test_image_mean_needs_uniform_images_when_token_norm_is_fixed():
    """sac_mode token の理由: トークンのノルムの 2 乗が D にそろうとき，画像ごとの平均のノルムの 2 乗は D 以下で，D に届くのは
    同じ画像のトークンがすべて同じときだけ．画像ごとの平均に Σ_h = I（平均してノルムの 2 乗 D）を求めると，画像の中が一様になる．"""
    b, k, d = 64, 16, 32
    tok = torch.nn.functional.normalize(torch.randn(b, k, d), dim=-1) * math.sqrt(d)
    assert (tok.mean(1).square().sum(-1) < d).all()
    same = tok[:, :1].expand(b, k, d)
    torch.testing.assert_close(same.mean(1).square().sum(-1), torch.full((b,), float(d)))


def _dp_token_worker(rank: int, world: int, path: str, x, w0, u, k: int, out_dir: str):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=world)
    b = x.shape[0] // world
    w = w0.clone().requires_grad_()
    xs = x[rank * b:(rank + 1) * b].clone().requires_grad_()
    tok = xs @ w  # (b, k, d)
    v = sacreg_loss(gather_rows(_sampler(k, rank=rank)(tok, 0)), u, eps=1e-4)
    v.backward()
    g = w.grad.clone()
    dist.all_reduce(g)
    torch.save({"value": v.detach(), "w_grad": g / world}, os.path.join(out_dir, f"t{rank}.pt"))
    dist.destroy_process_group()


@pytest.mark.dist
def test_token_mode_data_parallel_matches_single_process(tmp_path):
    """2 プロセスで画像を半分ずつ持ち，選んだトークンを勾配つきで集めると，値と重みの勾配が 1 プロセスと一致する
    （全トークンを選ぶので，選ぶ順の違いは R に効かない）．"""
    import torch.multiprocessing as mp

    torch.manual_seed(0)
    b, k, d_in, d, dp = 8, 6, 5, 12, 4
    x = torch.randn(b, k, d_in)
    w0 = torch.randn(d_in, d)
    u = random_slice(d, dp, 3)
    mp.spawn(_dp_token_worker, args=(2, str(tmp_path / "init_t"), x, w0, u, k, str(tmp_path)), nprocs=2)
    w = w0.clone().requires_grad_()
    v = sacreg_loss(_sampler(k)(x @ w, 0), u, eps=1e-4)
    v.backward()
    for r in range(2):
        got = torch.load(tmp_path / f"t{r}.pt")
        torch.testing.assert_close(got["value"], v.detach())
        torch.testing.assert_close(got["w_grad"], w.grad)


def test_sac_mode_is_validated(tmp_path):

    over = ["optim.batch_size=8", "optim.compile=false", "ca.n_clusters=64"]
    with pytest.raises(ValueError, match="reg.sac.mode"):  # 読み込みで止まる
        _load("ca-d-s12-227m-sac.yaml", overrides=["reg.sac.mode=patch", *over])
    cfg = _load("ca-d-s12-227m-sac.yaml", overrides=over)
    cfg["reg"]["sac"]["mode"] = "patch"  # 読み込みの後の検査も止める
    with pytest.raises(ValueError, match="reg.sac.mode"):
        build_trainer(cfg, tmp_path, torch.device("cpu"))


@pytest.mark.gpu
def test_capi_step_token_mode_and_default_unchanged(monkeypatch, tmp_path):
    """sac_mode を省いた設定と image は同じ損失（既定の挙動は変わらない）．token は別の R を足し，h のノルムの 2 乗と
    トークンの平均のノルムの 2 乗を記録する．CAPI の損失はどれも同じ．"""

    patch_jepa(monkeypatch, "single_view", _fixed_view)
    logs = {}
    for name, extra in (("default", []), ("image", ["reg.sac.mode=image"]),
                        ("token", ["reg.sac.mode=token", "reg.sac.tokens_per_image=4"])):
        tr = _trainer(tmp_path, ["reg.sac.weight=0.5", *extra])
        added = {}
        tr.rec.add = lambda k, v, added=added: added.__setitem__(k, v)
        tr.rec.add_table = lambda k, v: None
        tr.scalar_every = 1
        tr.train_step([_batch(tr, 8)])
        logs[name] = {k: torch.as_tensor(v).float() for k, v in added.items()}
    d, i, t = logs["default"], logs["image"], logs["token"]
    for k in ("loss/total", "loss/sacreg", "loss/jepa"):
        torch.testing.assert_close(d[k], i[k])
    torch.testing.assert_close(t["loss/jepa"], i["loss/jepa"])
    assert not torch.allclose(t["loss/sacreg"], i["loss/sacreg"])
    for k in ("collapse/h_sqnorm", "collapse/token_mean_sqnorm"):
        assert k in t and torch.isfinite(t[k]).all(), k
    # 正規化の後のトークンのノルムの 2 乗は約 D なので，その平均のノルムの 2 乗は D 以下
    assert 0 < float(t["collapse/token_mean_sqnorm"]) <= float(t["collapse/h_sqnorm"]) * 1.0001 + 1e-6
    assert float(t["collapse/h_sqnorm"]) <= 384 * 1.01
