"""Gram anchoring と中ほどのブロックの SACReg（capi）の試験: 損失の値と勾配，設定の確かめ，重みの予定，学習への組み込み．"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests.support.trainers import build_trainer, make_trainer, patch_jepa, synthetic

REPO = Path(__file__).resolve().parents[2]


def test_gram_loss_zero_scale_invariant_and_only_student_gets_gradient():
    from pathssl.train.jepa import gram_anchor_loss

    g = torch.Generator().manual_seed(0)
    a = torch.randn(3, 10, 16, generator=g)
    assert gram_anchor_loss(a, a).item() == pytest.approx(0.0, abs=1e-6)
    # パッチごとの大きさに依らない（L2 で正規化してから内積をとる）
    scale = torch.rand(3, 10, 1, generator=g) + 0.5
    assert gram_anchor_loss(a * scale, a).item() == pytest.approx(0.0, abs=1e-6)
    s = torch.randn(3, 10, 16, generator=g).requires_grad_()
    anchor = a.clone().requires_grad_()
    v = gram_anchor_loss(s, anchor.detach())
    v.backward()
    assert v.item() > 0 and torch.isfinite(s.grad).all() and anchor.grad is None
    # (1/(B·K²)) Σ の平均
    xs = torch.nn.functional.normalize(s.detach(), dim=-1)
    xa = torch.nn.functional.normalize(a, dim=-1)
    want = ((xs @ xs.transpose(1, 2) - xa @ xa.transpose(1, 2)) ** 2).sum() / (3 * 10 * 10)
    torch.testing.assert_close(v.detach(), want)


def test_gram_loss_sees_within_image_collapse():
    """画像の中のパッチが似てくる（同じ画像の cos が上がる）と，多様な錨との差が大きくなる．"""
    from pathssl.train.jepa import gram_anchor_loss

    g = torch.Generator().manual_seed(1)
    anchor = torch.randn(2, 12, 32, generator=g)
    common = torch.randn(2, 1, 32, generator=g)
    vals = [gram_anchor_loss(anchor + c * common, anchor).item() for c in (0.0, 1.0, 3.0)]
    assert vals[0] < vals[1] < vals[2]


def test_rms_matches_final_norm_scale():
    from pathssl.train.jepa import _rms

    x = torch.randn(4, 7, 384) * 5 + 2
    y = _rms(x.bfloat16())
    assert y.dtype == torch.float32
    torch.testing.assert_close(y.square().mean(-1), torch.ones(4, 7), atol=1e-3, rtol=0)


def test_gram_weight_schedule():
    from pathssl.methods.regularizers.gram import GramAnchor

    me = GramAnchor(weight=2.0, start=1000, warmup=500, batch_size=100, anchor_path=None)
    f = me.weight_at
    assert f(0) == 0.0 and f(10) == 0.0
    assert f(15) == pytest.approx(2.0)  # 1,500 サンプル: (1500 − 1000) / 500 = 1
    assert f(12) == pytest.approx(2.0 * 200 / 500)
    assert f(100) == 2.0
    me.warmup = 0
    assert f(9) == 0.0 and f(10) == 2.0


def _load(*files: str, overrides=()):
    from tests.support.trainers import load_cfg

    return load_cfg(*files, overrides=overrides)


def test_defaults_are_off():
    cfg = _load("ca-d-s12-227m.yaml")
    r = cfg["reg"]
    assert r["gram"]["weight"] == 0.0 and r["gram"]["anchor"] is None and r["sac"]["layers"] == []


@pytest.mark.parametrize("extra, err", [
    (["reg.sac.layers=[3]"], "reg.sac.weight と mode token"),
    (["reg.sac.weight=0.1", "reg.sac.mode=image", "reg.sac.layers=[3]"], "reg.sac.weight と mode token"),
    (["reg.sac.weight=0.1", "reg.sac.mode=token", "reg.sac.layers=[11]"], "重ならない番号"),
    (["reg.sac.weight=0.1", "reg.sac.mode=token", "reg.sac.layers=[3,3]"], "重ならない番号"),
])
def test_sac_layers_validated(tmp_path, extra, err):

    cfg = _load("ca-d-s12-227m.yaml", overrides=["optim.batch_size=8", "optim.compile=false", "ca.n_clusters=64",
                                                 "ca.compile_clustering=false", *extra])
    with pytest.raises(ValueError, match=err):
        build_trainer(cfg, tmp_path, torch.device("cpu"))


def test_gram_needs_anchor(tmp_path):

    cfg = _load("ca-d-s12-227m.yaml", overrides=["optim.batch_size=8", "optim.compile=false", "ca.n_clusters=64",
                                                 "ca.compile_clustering=false", "reg.gram.weight=1.0"])
    with pytest.raises(SystemExit, match="reg.gram.anchor"):
        build_trainer(cfg, tmp_path, torch.device("cpu"))


def _fixed_view(img, spec, g, color=True):
    x = img[:, :, 84:308, 84:308].float().div(255.0).sub(0.5)
    return x, x


def _trainer(tmp_path: Path, extra=()):
    cfg = _load("ca-d-s12-227m-sactok-b0119.yaml", overrides=[
        "optim.batch_size=8", "optim.compile=false", "ca.n_clusters=64", "optim.warmup=0", "log.probe_extra_every=null",
        "ca.cluster_dtype=float32", "ca.compile_clustering=false", "reg.sac.tokens_per_image=4", *extra])
    cfg["paths"]["probe_nuclei"] = None
    dev = torch.device("cuda", 0)
    return make_trainer(cfg, tmp_path, dev)


def _batch(tr, n: int):
    return synthetic(tr, n, 0)


def _step(tr):
    added = {}
    tr.rec.add = lambda k, v, added=added: added.__setitem__(k, v)
    tr.rec.add_table = lambda k, v: None
    tr.scalar_every = 1
    tr.train_step([_batch(tr, 8)])
    return {k: torch.as_tensor(v).float().cpu() for k, v in added.items()}


@pytest.mark.gpu
def test_capi_step_layer_sac_and_gram(monkeypatch, tmp_path):
    """中ほどのブロックの R と Gram の損失が加わり，記録される．CAPI の損失と最後の出力の R は，足さない学習と同じ．"""

    patch_jepa(monkeypatch, "single_view", _fixed_view)
    base = _trainer(tmp_path)
    anchor = tmp_path / "anchor.pt"
    torch.save({"config": base.cfg, "teacher": base.teacher.state_dict()}, anchor)  # 学習前の同じ重みを錨にする
    off = _step(base)
    lay = _step(_trainer(tmp_path, ["reg.sac.layers=[3,7]"]))
    gra = _step(_trainer(tmp_path, ["reg.gram.weight=2.0", f"reg.gram.anchor={anchor}"]))
    for log in (lay, gra):
        torch.testing.assert_close(log["loss/jepa"], off["loss/jepa"])
        torch.testing.assert_close(log["loss/sacreg"], off["loss/sacreg"])
    assert "loss/sacreg_block3" not in off and "loss/gram" not in off
    r3, r7 = lay["loss/sacreg_block3"], lay["loss/sacreg_block7"]
    assert torch.isfinite(r3) and torch.isfinite(r7) and not torch.allclose(r3, r7)
    torch.testing.assert_close(lay["loss/total"] - off["loss/total"], 0.119 * (r3 + r7), rtol=1e-3, atol=1e-5)
    assert float(gra["loss/gram"]) > 0 and float(gra["loss/gram_weight"]) == 2.0
    torch.testing.assert_close(gra["loss/total"] - off["loss/total"], 2.0 * gra["loss/gram"], rtol=1e-3, atol=1e-5)
