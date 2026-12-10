"""共通の値（``configs/train/base.yaml``．CAPI の公開コードの式と値に合わせた CA）がそのまま学習のエンジンを作り，
決めた値（K 1,024 と位置ごとの Sinkhorn-Knopp，パッチ 14，rope2d，drop_path 0.2，inverse_capi，予測する数 int，
optim.schedule: capi，資源で移した最適化の値）になっていること．"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import torch

from pathssl.backbone import CAPI_LAYOUT
from pathssl.train.config import load_train_config
from tests.support import golden as G
from tests.support.trainers import capture_records, load_cfg, make_trainer, synthetic

BASE = G.CURRENT_BASE


def _engine(cfg):
    from pathssl.train.engine import Engine

    with torch.device("meta"), tempfile.TemporaryDirectory() as tmp:
        return Engine(cfg, Path(tmp), torch.device("meta"))


def test_base_is_current_form_with_the_decided_values():
    cfg = load_train_config([BASE])
    assert cfg["version"] == 2 and cfg["ssl"]["method"] == "ca" and "jepa" not in cfg
    assert cfg["mask"] == {"kind": "inverse_capi", "mask_ratio": 0.65, "roll": True}
    assert cfg["query"] == {"select": "first", "count": "int", "ratio": 0.2}
    ca, o = cfg["ca"], cfg["optim"]
    assert (ca["n_clusters"], ca["sk_groups"], ca["temp_teacher"], ca["temp_student"], ca["sinkhorn_iters"]) == (
        1024, None, 0.06, 0.12, 3)
    assert (ca["pred_pos"], ca["centroid_lr_scale"], ca["centroid_wd_scale"], ca["patch_embed_lr_scale"]) == (
        "rope2d", 0.5, 0.1, 0.2)
    assert (o["schedule"], o["batch_size"], o["lr"], o["fixed_weight_decay"], o["ema_schedule"], o["ema_lr_scale"],
            o["ema_lr_power"], o["betas"], o["clip_grad"], o["lr_truncate_cos"], o["warmup"], o["total_samples"]) == (
        "capi", 1024, 1e-3, 0.0125, "lr", 4.0, 1 / 16, [0.9, 0.95], None, 0.8, 0.15, 227_000_000)


def test_base_builds_the_engine_as_decided():
    from pathssl.train.engine import CapiSchedules

    cfg = load_train_config([BASE], overrides=["paths.runs=/runs"])
    tr = _engine(cfg)
    s = tr.spec
    assert (s.width, s.depth, s.heads, s.patch, s.grid, s.registers, s.pos) == (384, 12, 6, 14, 16, 16, "rope2d")
    assert {k: getattr(s, k) for k in CAPI_LAYOUT} == CAPI_LAYOUT and s.moe_blocks == ()
    assert {b.drop_path for b in tr.student.backbone.blocks} == {0.2}
    assert {b.drop_path for b in tr.student.predictor.blocks} == {0.2}
    assert len(tr.student.predictor.blocks) == 6
    assert tr.mask_kind() == ("inverse_capi", {"mask_ratio": 0.65, "roll": True})
    assert tr.algo.query_rule() == ("first", "int", 0.2)
    sched = tr.sched
    assert type(sched) is CapiSchedules and sched.warmup == round(0.15 * sched.total)
    assert sched.at(sched.warmup - 1)["lr"] == 1e-3
    assert sched.at(sched.warmup)["ema"] == (1 - 4 * 1e-3) ** (1 / 16)
    assert round(sched.at(sched.warmup)["ema"], 5) == 0.99975
    assert tr.algo.run_facts() == {"sk_groups": 256, "sk_tokens_per_group": 1024, "n_clusters": 1024,
                                   "sk_tokens_per_cluster": 1.0}  # B/K = 1（位置ごとの Sinkhorn-Knopp）


@pytest.mark.parametrize("override", ["ca.n_clusters=2048", "optim.batch_size=512"])
def test_base_stops_when_a_position_has_fewer_tokens_than_k(override):
    cfg = load_train_config([BASE], overrides=["paths.runs=/runs", override])
    with pytest.raises(SystemExit, match="ca.n_clusters"):
        _engine(cfg)


def test_run_info_records_method_facts(tmp_path):
    cfg, _ = G.family_config("ca_base")
    tr = make_trainer(cfg, tmp_path, run_dir=tmp_path / "run")
    tr.write_run_info(cfg)
    info = json.loads((tmp_path / "run" / "run_info.json").read_text(encoding="utf-8"))
    assert info["method_facts"] == tr.algo.run_facts() and info["method_facts"]["sk_tokens_per_cluster"] == 1.0


@pytest.mark.parametrize("over, world", [(["optim.accum_steps=2"], 1), ([], 2), (["optim.accum_steps=2"], 2)])
def test_b_over_k_counts_the_whole_update(over, world):
    """B/K の B は 1 回の更新の全体の枚数（全 GPU と勾配を蓄積する全回）．1 回の forward の GPU ごとの枚数ではない．"""
    cfg = load_train_config([BASE], overrides=["paths.runs=/runs", *over])
    tr = _engine(cfg)
    if world > 1:  # データ並列の数を与えた場合の値（エンジンの数え方で 1 回の forward の枚数を割る）
        tr.world = world
        tr.local_batch = tr.batch // (world * tr.accum)
    assert tr.local_batch < 1024
    assert tr.algo.run_facts()["sk_tokens_per_group"] == 1024 and tr.algo.run_facts()["sk_tokens_per_cluster"] == 1.0


def _sched_scalars(cfg, tmp_path):
    with G.cpu_session():
        tr = make_trainer(cfg, tmp_path)
        scalars, _ = capture_records(tr)
        tr.train_step([synthetic(tr, tr.local_batch, seed=i) for i in range(tr.accum)])
    return {k: float(v[0]) for k, v in scalars.items() if k.startswith("sched/")}


def test_base_records_the_schedule_values_it_uses(tmp_path):
    """log.sched_record: used: weight decay は fixed_weight_decay，温度は CA の teacher の温度．DINO の予定の表の
    weight decay（0.04→0.4）と温度（0.04→0.07）は記録しない．"""
    cfg, _ = G.family_config("ca_base")
    got = _sched_scalars(cfg, tmp_path)
    assert set(got) == {"sched/lr", "sched/wd", "sched/ema", "sched/temp"}
    assert got["sched/wd"] == pytest.approx(0.0125) and got["sched/temp"] == pytest.approx(0.06)


def test_ijepa_records_no_temperature_unless_all_is_asked(tmp_path):
    cfg, _ = G.family_config("ij_d12")
    assert cfg["log"]["sched_record"] == "all"
    every = _sched_scalars(cfg, tmp_path)  # sched_record: all は予定の表のすべて
    assert set(every) == {"sched/lr", "sched/wd", "sched/ema", "sched/temp"}
    cur = {**cfg, "log": {**cfg["log"], "sched_record": "used"}}
    got = _sched_scalars(cur, tmp_path)
    assert set(got) == {"sched/lr", "sched/wd", "sched/ema"}  # I-JEPA は温度を使わない
    assert got["sched/wd"] == every["sched/wd"]  # fixed_weight_decay が無ければ予定の値



def test_base_predicts_33_of_166_and_unset_ratio_keeps_the_schema_default():
    """共通の値の予測する位置の割合 0.2: 256 位置で隠した 166 個から int(166 × 0.2) = 33 個．キーを書いていない設定は
    既定値の表（schema）の値のまま．"""
    from pathssl.masking import n_pred
    from pathssl.train.schema import QueryConfig

    cfg = load_train_config([BASE])
    hidden = 256 - (256 - int(0.65 * 256))
    assert hidden == 166 and n_pred(cfg["query"]["count"], hidden, cfg["query"]["ratio"]) == 33
    assert QueryConfig().ratio is None
    assert load_cfg("ca-d-s12-227m.yaml")["query"]["ratio"] == 0.05


def test_base_warmup_is_15_percent_and_unset_warmup_keeps_the_schema_default():
    """共通の値の warmup は 15%．キーを書いていない設定は既定値の表（schema）の 0.1．"""
    from pathssl.train.schema import OptimConfig

    assert load_train_config([BASE])["optim"]["warmup"] == 0.15
    assert OptimConfig().warmup == 0.1
    assert load_cfg("ca-d-s12-227m.yaml")["optim"]["warmup"] == 0.1
    assert load_cfg("d12.yaml")["optim"]["warmup"] == 0.1
