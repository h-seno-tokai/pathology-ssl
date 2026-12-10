"""C-JEPA の VICReg（student の見えるパッチの出力の平均にかける項）と，線形の学習の予定の試験．"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pathssl.train.trainer import Schedules
from tests.support.trainers import load_cfg, make_trainer, patch_jepa, synthetic

REPO = Path(__file__).resolve().parents[2]


def _sched(**kw) -> Schedules:
    base = dict(total=100, lr=1.0, min_lr=0.0, warmup=0, wd=(0.04, 0.4), ema=(0.996, 1.0), temp=(0.04, 0.07),
                temp_warmup=0, freeze_last=0)
    return Schedules(**{**base, **kw})


def test_linear_schedule_values():
    s = _sched(wd_shape="linear", ema_shape="linear")
    for step, t in ((0, 0.0), (25, 0.25), (50, 0.5), (100, 1.0), (150, 1.0)):
        v = s.at(step)
        assert v["wd"] == pytest.approx(0.04 + 0.36 * t)
        assert v["ema"] == pytest.approx(0.996 + 0.004 * t)


def test_cosine_schedule_unchanged_and_shapes_independent():
    s = _sched()
    assert s.at(50)["ema"] == pytest.approx(0.998)
    assert s.at(10)["ema"] == pytest.approx(1.0 + 0.5 * (0.996 - 1.0) * (1 + np.cos(np.pi * 0.1)))
    mixed = _sched(ema_shape="linear")  # weight decay は cosine のまま
    assert mixed.at(10)["ema"] == pytest.approx(0.9964)
    assert mixed.at(10)["wd"] == pytest.approx(s.at(10)["wd"])


def test_unknown_schedule_shape_rejected():
    with pytest.raises(ValueError):
        _sched(ema_shape="step")


# ---------------------------------------------------------------------------- GPU が要る試験


def _fixed_view(img, spec, g, color=True):
    x = img[:, :, 84:308, 84:308].float().div(255.0).sub(0.5)
    return x, x


def _trainer(tmp_path: Path, preset: str = "D12", extra: list[str] = ()):
    cfg = load_cfg("ij-d12.yaml", overrides=[
        f"model.preset={preset}", "optim.batch_size=8", "optim.compile=false", "optim.clip_grad=1.0e9",
        "ssl.moe_aux_weight=0.0", *extra])
    dev = torch.device("cuda", 0)
    return make_trainer(cfg, tmp_path, dev, run_dir=tmp_path)


def _batch(tr, n: int = 8):
    return synthetic(tr, n, 0)


@pytest.mark.gpu
def test_ctx_terms_are_on_visible_patch_mean_and_enter_loss(monkeypatch, tmp_path):
    """項は student の見えるパッチの出力（最後の LayerNorm の後）の画像ごとの平均にかかり，値と重みが合う．"""
    from pathssl.ssl import gather_tokens, latent_regression_loss, variance_covariance_loss

    patch_jepa(monkeypatch, "single_view", _fixed_view)
    w = {"ctx_var_weight": 0.5, "ctx_cov_weight": 0.3, "ctx_sim_weight": 0.7}
    tr = _trainer(tmp_path, extra=[f"jepa.{k}={v}" for k, v in w.items()] +
                  ["reg.vicreg.var_weight=0.0", "reg.vicreg.cov_weight=0.0", "reg.vicreg.gather=false"])
    batch = _batch(tr)
    r = tr.algo._micro_step(batch, 0, keep_outputs=True)

    dev = tr.device
    x, _ = _fixed_view(batch["img"].to(dev), None, None)
    keep, tgt = batch["ctx"].to(dev), batch["tgt"].to(dev)
    j = tr.cfg["ijepa"]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        so = tr.student.backbone(x, keep=keep)
        to = tr.teacher.backbone(x, layers=list(j["layers"]))
        o = tr.student(x, keep, tgt)
    z = so["patch"].float().mean(1)
    assert so["patch"].shape[1] == keep.shape[1]  # 見えるパッチだけ
    torch.testing.assert_close(o["ctx"].float(), z, rtol=1e-3, atol=1e-3)
    v, c = variance_covariance_loss(z, gather=False)
    sim = F.mse_loss(z, to["patch"].float().mean(1))
    p = r["parts"]
    torch.testing.assert_close(p["ctx_var"], v, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(p["ctx_cov"], c, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(p["ctx_sim"], sim, rtol=1e-3, atol=1e-4)
    assert "var" not in p and "cov" not in p  # CLS の項は 0 にしたので入らない
    # 損失 = 予測の損失 + CLS の予測の損失 + 重み × 3 つの項
    t_full = torch.cat([h[:, tr.student.skip:] for h in to["layers"]], dim=-1)
    main = latent_regression_loss(o["pred"], gather_tokens(t_full, tgt), kind=str(j["loss"]),
                                  n_layers=len(j["layers"]), per_image=True).mean()
    expect = main + float(j["cls_weight"]) * p["cls"] + w["ctx_var_weight"] * v + w["ctx_cov_weight"] * c \
        + w["ctx_sim_weight"] * sim
    torch.testing.assert_close(r["loss"].detach(), expect, rtol=2e-3, atol=2e-3)
    assert "ctx_std" in p


@pytest.mark.gpu
def test_ctx_terms_reach_backbone_and_zero_weight_is_old_behavior(monkeypatch, tmp_path):
    """重みを 0 にすると今までと同じ勾配，重みを与えると最後の LayerNorm にも勾配が変わる（項が backbone に届く）．"""
    patch_jepa(monkeypatch, "single_view", _fixed_view)

    def grads(extra):
        tr = _trainer(tmp_path, extra=extra)
        got = {}

        def capture():
            for n, p in tr.student.named_parameters():
                if p.grad is not None:
                    got[n] = p.grad.detach().float().clone()

        tr.opt.step = capture
        tr.train_step([_batch(tr)])
        return got

    base = grads([])
    zero = grads(["reg.vicreg.ctx_var_weight=0.0", "reg.vicreg.ctx_cov_weight=0.0", "reg.vicreg.ctx_sim_weight=0.0"])
    for k in base:
        torch.testing.assert_close(zero[k], base[k])
    on = grads(["reg.vicreg.ctx_var_weight=1.0", "reg.vicreg.ctx_cov_weight=1.0", "reg.vicreg.ctx_sim_weight=1.0"])
    rel = lambda k: ((on[k] - base[k]).norm() / base[k].norm()).item()  # noqa: E731
    assert rel("backbone.norm.weight") > 1e-2  # 最後の LayerNorm（見えるパッチの出力）に届く
    assert rel("backbone.blocks.0.attn.qkv.weight") > 1e-3  # 最初のブロックまで届く
    preds = [k for k in base if k.startswith("predictor.")]
    assert max(rel(k) for k in preds) < 1e-5  # predictor は項の経路にないので変わらない


@pytest.mark.gpu
def test_ctx_weights_rejected_outside_ijepa_and_for_single_image_forward(tmp_path):
    from tests.support.trainers import build_trainer

    cfg = load_cfg("ca-d12.yaml", overrides=[
        "optim.batch_size=8", "ca.n_clusters=8", "optim.compile=false", "reg.vicreg.ctx_var_weight=0.025"])
    with pytest.raises(ValueError, match="ijepa だけ（capi）"):  # CAPI 型の手法の検査
        build_trainer(cfg, tmp_path, torch.device("cuda", 0))
    with pytest.raises(ValueError):  # 1 回の forward が 1 枚では分散を計算できない
        _trainer(tmp_path, extra=["optim.accum_steps=8", "reg.vicreg.gather=false", "reg.vicreg.ctx_var_weight=0.025"])


@pytest.mark.gpu
def test_resume_with_different_schedule_shape_rejected(tmp_path):
    tr = _trainer(tmp_path, extra=["optim.ema_schedule=linear", "optim.wd_schedule=linear"])
    ok = {"config": {"optim": {"accum_steps": 1, "ema_schedule": "linear", "wd_schedule": "linear"}}}
    tr._check_accum(ok)
    for k in ("ema_schedule", "wd_schedule"):
        bad = {"config": {"optim": {**ok["config"]["optim"], k: "cosine"}}}
        with pytest.raises(ValueError):
            tr._check_accum(bad)
