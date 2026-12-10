"""CAPI 型の学習と評価: CLS を学習しないこと，predictor の EMA の保存，predictor で束ねる読み出し（readout ``pred``），
クラスタリングの logit，teacher のモメンタム 1 − 学習率の予定の試験．"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pathssl.ssl.cross_pos import cross_pos
from pathssl.eval.features import load_teacher
from pathssl.backbone import ViTSpec, build_vit
from pathssl.nn.norm import LN_EPS
from pathssl.ssl import CrossPredictor, OnlineClustering, capi_predictor
from pathssl.train.trainer import Schedules
from tests.support.trainers import build_trainer, load_cfg, patch_jepa

REPO = Path(__file__).resolve().parents[2]
SMALL = dict(width=32, depth=2, heads=2, img_size=64, registers=2)
JEPA = {"pred_dim": 32, "pred_depth": 2, "pred_heads": 2, "n_clusters": 16, "pred_pos": "sincos"}
SPEC = ViTSpec(**SMALL)  # 学習する絶対位置の backbone（predictor の位置の解釈）


def _manual_pool(p: CrossPredictor, prefix, patch):
    mem = torch.cat([prefix, patch + p.pos.mem_pos_embed[None]], dim=1)
    q = (p.mask_token + p.pos.pos_embed[None]).expand(patch.shape[0], -1, -1)
    q = p.blocks[0](q, mem)
    return F.layer_norm(q, (q.shape[-1],), eps=LN_EPS).mean(1)


def test_pool_uses_first_block_on_all_positions():
    torch.manual_seed(0)
    p = CrossPredictor(enc_dim=32, dim=32, depth=2, heads=2, grid=4, n_out=16, pos=cross_pos("sincos", 32, 32, 4)).eval()
    prefix, patch = torch.randn(3, 3, 32), torch.randn(3, 16, 32)
    with torch.no_grad():
        got = p.pool(prefix, patch)
        assert got.shape == (3, 32)
        assert torch.allclose(got, _manual_pool(p, prefix, patch), atol=1e-5)
        before = got.clone()
        for q in p.blocks[1].parameters():  # 2 つ目のブロックと最後のヘッドは使わない
            q.add_(1.0)
        p.head.weight.add_(1.0)
        assert torch.allclose(p.pool(prefix, patch), before)
        assert torch.allclose(p.pool(prefix[:1], patch[:1]), before[:1], atol=1e-5)  # 画像ごとに独立
        assert p.pool(prefix, torch.randn(3, 9, 32)).shape == (3, 32)  # 格子が違えば位置埋め込みを補間する
        with pytest.raises(ValueError):
            p.pool(prefix, torch.randn(3, 10, 32))


def test_vit_readout_pred_uses_pooler():
    torch.manual_seed(0)
    vit = build_vit(ViTSpec(**SMALL, readout="pred")).eval()
    x = torch.randn(2, 3, 64, 64)
    with pytest.raises(ValueError):
        vit(x)  # pooler がなければ止める
    vit.pooler = capi_predictor(32, 4, JEPA, spec=vit.spec).eval()
    with torch.no_grad():
        out = vit(x)
        prefix = torch.cat([out["cls_token"][:, None], out["reg"]], dim=1)
        assert torch.allclose(out["cls"], vit.pooler.pool(prefix, out["patch"]), atol=1e-5)
        with pytest.raises(ValueError):
            vit(x, keep=torch.arange(4).expand(2, -1))


def test_capi_predictor_requires_the_backbone_spec():
    with pytest.raises(TypeError):
        capi_predictor(32, 4, JEPA)  # spec を省くと学習する絶対位置として読まない（キーワードの必須の引数）
    with pytest.raises(ValueError):
        capi_predictor(32, 8, JEPA, spec=SPEC)  # 格子が spec と違う


def test_capi_predictor_requires_backbone_width():
    with pytest.raises(ValueError):
        capi_predictor(32, 4, {**JEPA, "pred_dim": 16}, spec=SPEC)


def _save_ckpt(path: Path, method: str, with_pred: bool) -> tuple[dict, dict]:
    torch.manual_seed(0)
    vit = build_vit(ViTSpec(**SMALL))
    pred = capi_predictor(32, 4, JEPA, spec=vit.spec)
    teacher = {f"backbone.{k}": v for k, v in vit.state_dict().items()}
    if with_pred:
        teacher.update({f"predictor.{k}": v for k, v in pred.state_dict().items()})
    cfg = {"version": 2, "model": dict(SMALL), "ssl": {"method": method}, method: dict(JEPA)}
    torch.save({"config": cfg, "teacher": teacher}, path)
    return vit.state_dict(), pred.state_dict()


def test_load_teacher_defaults_to_predictor_readout_for_capi(tmp_path):
    path = tmp_path / "teacher.pt"
    _, pred_sd = _save_ckpt(path, "ca", with_pred=True)
    bb, _ = load_teacher(path, torch.device("cpu"))
    assert bb.spec.readout == "pred" and bb.pooler is not None
    assert all(torch.equal(v, pred_sd[k]) for k, v in bb.pooler.state_dict().items())
    with torch.no_grad():
        assert bb(torch.randn(2, 3, 64, 64))["cls"].shape == (2, 32)
    mean, _ = load_teacher(path, torch.device("cpu"), model={"readout": "mean"})  # 上書きすればそれに従う
    assert mean.spec.readout == "mean" and mean.pooler is None


def test_load_teacher_without_predictor_keeps_config_readout(tmp_path):
    path = tmp_path / "teacher.pt"
    _save_ckpt(path, "ca", with_pred=False)  # predictor を保存する前の CAPI 型のチェックポイント
    bb, _ = load_teacher(path, torch.device("cpu"))
    assert bb.spec.readout == "cls"
    with pytest.raises(ValueError):
        load_teacher(path, torch.device("cpu"), model={"readout": "pred"})
    path2 = tmp_path / "ijepa.pt"
    _save_ckpt(path2, "ijepa", with_pred=True)
    assert load_teacher(path2, torch.device("cpu"))[0].spec.readout == "cls"


def test_clustering_logits_bias_and_stable_sinkhorn():
    torch.manual_seed(0)
    oc = OnlineClustering(8, 4, sinkhorn_iters=3)
    with torch.no_grad():
        oc.bias.copy_(torch.tensor([0.0, 1.0, 2.0, 3.0]))
    x = torch.randn(5, 2, 8)
    ref = F.normalize(x, dim=-1) @ oc.centroids.detach().T + oc.bias.detach()
    assert torch.allclose(oc.logits(x), ref, atol=1e-5)
    q = oc.sinkhorn(3.0 * torch.randn(16, 3, 4))  # logit / 0.06 の標準偏差 50 でも溢れず，0 に潰れない
    assert torch.isfinite(q).all() and torch.allclose(q.sum(-1), torch.ones(16, 3), atol=1e-4)


def test_ema_one_minus_lr_schedule():
    s = Schedules(total=100, lr=1e-3, min_lr=0.0, warmup=10, wd=(0.1, 0.1), ema=(0.5, 0.5), temp=(0.04, 0.07),
                  temp_warmup=0, freeze_last=0, warmup_start=0.1, ema_shape="lr")
    for step in (0, 5, 10, 50, 100):
        v = s.at(step)
        assert v["ema"] == pytest.approx(1 - v["lr"])
    assert s.at(10)["ema"] == pytest.approx(0.999)
    with pytest.raises(ValueError):
        Schedules(total=1, lr=1.0, min_lr=0.0, warmup=0, wd=(0, 0), ema=(1, 1), temp=(1, 1), temp_warmup=0,
                  freeze_last=0, wd_shape="lr")  # weight decay には使えない


def test_cooldown_from_middle():
    kw = dict(total=1000, lr=1e-3, min_lr=0.0, warmup=100, wd=(0.025, 0.025), ema=(0.5, 0.5), temp=(0.04, 0.07),
              temp_warmup=0, freeze_last=0, ema_shape="lr", lr_truncate=0.8, ema_lr_scale=4.0, ema_lr_power=0.0625)
    base = Schedules(**kw)
    hold = Schedules(**kw, cooldown_start=400, cooldown_steps=200)
    follow = Schedules(**kw, cooldown_start=400, cooldown_steps=200, cooldown_ema="lr")
    for step in (0, 50, 100, 399):  # 冷却の前は元の予定と同じ
        assert hold.at(step) == base.at(step)
    lr0, ema0 = base.at(400)["lr"], base.at(400)["ema"]
    assert hold.at(400)["lr"] == pytest.approx(lr0)
    assert hold.at(500)["lr"] == pytest.approx(lr0 / 2)  # 直線で下げる
    assert hold.at(600)["lr"] == 0.0 and hold.at(900)["lr"] == 0.0
    assert hold.at(550)["ema"] == pytest.approx(ema0)  # hold は冷却を始めた時点の係数
    assert follow.at(500)["ema"] == pytest.approx((1 - 4.0 * lr0 / 2) ** 0.0625)  # lr は学習率に従う
    assert follow.at(600)["ema"] == pytest.approx(1.0)
    assert hold.at(500)["wd"] == base.at(500)["wd"] and hold.at(500)["temp"] == base.at(500)["temp"]
    with pytest.raises(ValueError):
        Schedules(**kw, cooldown_start=400, cooldown_steps=0)
    with pytest.raises(ValueError):
        Schedules(**kw, cooldown_start=400, cooldown_steps=10, cooldown_ema="cosine")


# ---------------------------------------------------------------------------- 設定


def _load(*files: str, overrides=()):
    from tests.support.trainers import load_cfg

    return load_cfg(*files, overrides=overrides)


def test_capi_config_without_values_is_rejected():
    """capi だけの値は base.yaml で null．CA の設定を使わずに capi にすると，黙って学習せずに止まる．"""
    from pathssl.backbone import spec_from_dict
    from pathssl.train.jepa import CAPI_REQUIRED, check_capi_config

    from pathssl.methods.jepa_parts import _required

    cur = cfg = _load("ij-d12.yaml", overrides=["ssl.method=ca"])

    assert all(_required(cur, "ca", k)[0] is None for k in CAPI_REQUIRED)
    with pytest.raises(SystemExit, match="query.ratio"):
        check_capi_config(cfg, spec_from_dict(cfg["model"]))


@pytest.mark.parametrize("override", ["ca.pred_depth=12", "ca.pred_dim=192", "ca.n_clusters=4096",
                                      "ca.sk_groups=5", "query.ratio=0", "mask.mask_ratio=null"])
def test_capi_config_mismatch_is_rejected(override):
    from pathssl.backbone import spec_from_dict
    from pathssl.train.jepa import check_capi_config

    with pytest.raises((SystemExit, ValueError)):  # 値の範囲の誤りは読み込みで止まる
        cfg = _load("ca-d12.yaml", overrides=[override])
        check_capi_config(cfg, spec_from_dict(cfg["model"]))


def test_capi_n_pred():
    from pathssl.train.jepa import capi_n_pred

    assert capi_n_pred(127, 0.05) == 7 and capi_n_pred(166, 0.05) == 9 and capi_n_pred(10, 0.01) == 1
    assert capi_n_pred(5, 1.0) == 5


# ---------------------------------------------------------------------------- GPU が要る試験


def _fixed_view(img, spec, g, color=True):
    x = img[:, :, 84:308, 84:308].float().div(255.0).sub(0.5)
    return x, x


@pytest.mark.gpu
def test_capi_trainer_step_has_no_cls_term_and_ema_predictor(monkeypatch, tmp_path):
    """CA の 1 回の更新: CLS の項もヘッドもなく，teacher の predictor が EMA で動き，保存と途中の評価の読み出しに使われる．"""
    patch_jepa(monkeypatch, "single_view", _fixed_view)
    cfg = load_cfg("ca-d12.yaml", overrides=[
        "optim.batch_size=8", "ca.n_clusters=8", "optim.compile=false", "ssl.moe_aux_weight=0.0"])
    dev = torch.device("cuda", 0)
    tr = build_trainer(cfg, tmp_path, dev)
    tr._lookups = {k: torch.zeros(1, dtype=torch.long, device=dev) for k in ("project", "organ", "institution")}
    tr.n_groups = {"project": 1, "organ": 1, "institution": 1, "mag": 4}
    assert not hasattr(tr.student, "cls_head")
    assert tr.sched.at(0)["ema"] == pytest.approx(1 - tr.sched.at(0)["lr"])
    b = tr.synthetic_batch(8, torch.Generator().manual_seed(0), np.random.default_rng(0))
    b["worker"], b["state"] = 0, {}
    t0 = [p.detach().clone() for p in tr.teacher.predictor.parameters()]
    (r,) = tr.algo.steps([b], 0, True, [[] for _ in tr.moe])
    assert set(r["parts"]) >= {"centroid", "pos_mi"} and "cls" not in r["parts"] and "cls" not in r
    assert tr.student.backbone.register_tokens.shape[1] == 16
    tr.opt.zero_grad(set_to_none=True)
    tr.train_step([b])
    moved = [not torch.equal(a, p) for a, p in zip(t0, tr.teacher.predictor.parameters())]
    assert any(moved)
    keys = tr._teacher_state()["teacher"].keys()
    assert any(k.startswith("predictor.") for k in keys) and not any(".pooler." in k for k in keys)
    with tr._probe_backbone() as bb:
        assert bb.spec.readout == "pred"
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = bb(torch.randn(2, 3, 224, 224, device=dev))
        assert out["cls"].shape == (2, tr.spec.width)
    assert tr.teacher.backbone.spec.readout == "cls" and tr.teacher.backbone.pooler is None
