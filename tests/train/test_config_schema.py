"""学習の設定の型（``pathssl.train.schema``），読み込みの検査，run_info．"""

from __future__ import annotations

import json

import pytest
import torch
import yaml

from pathssl.train.config import load_train_config, local_file
from pathssl.train.schema import VERSION, ConfigError, as_current, defaults, validate
from tests.support import golden as G
from tests.support.trainers import REPO, load_cfg, make_trainer

BASE = REPO / "configs" / "train" / "base.yaml"


def test_version_is_required(tmp_path):
    f = tmp_path / "base.yaml"
    f.write_text(yaml.safe_dump({"ssl": {"method": "dino"}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="version"):
        load_train_config([f])
    with pytest.raises(ConfigError, match="version"):
        as_current({"ssl": {"method": "dino"}})
    cfg = {"version": VERSION, "ssl": {"method": "dino"}}
    out = as_current(cfg)
    assert out == cfg and out is not cfg


@pytest.mark.parametrize("data, word", [
    ({"reg": {"sac": {"wieght": 0.1}}}, "reg.sac.wieght"),
    ({"optim": {"lr": 1e-3, "betass": [0.9, 0.99]}}, "optim.betass"),
    ({"log": {"probe": 1}}, "log.probe"),
])
def test_unknown_key_in_any_level_stops(tmp_path, data, word):
    f = tmp_path / "x.yaml"
    f.write_text(yaml.safe_dump({"ssl": {"method": "dino"}, **data}), encoding="utf-8")
    with pytest.raises(ValueError, match=f"不明な項目.*{word}"):  # 読み込みの検査（型の検査より前）
        load_train_config([BASE, f])


@pytest.mark.parametrize("override", ["optim.lrr=1", "jepa.foo=1", "ca.foo=1", "log.probe.every=1", "foo=1"])
def test_override_key_must_exist(override):
    with pytest.raises(ValueError, match="上書きのキーが設定に無い"):
        load_cfg("ca-d-s12-227m.yaml", overrides=[override])


@pytest.mark.parametrize("override, word", [
    ("optim.lrr=1", "optim.lrr"), ("ca.foo=1", "ca.foo"), ("model.foo=1", "foo"), ("augment.foo=1", "foo"),
    ("optim.lr=abc", "optim.lr"), ("optim.wd_schedule=step", "optim.wd_schedule"),
    ("optim.batch_size=0", "optim.batch_size"), ("ca.pred_pos=rope", "ca.pred_pos"), ("seed=1.5", "seed"),
])
def test_bad_override_stops(override, word):
    with pytest.raises(ValueError, match=word):
        load_cfg("ca-d-s12-227m.yaml", overrides=[override])


def test_override_reads_exponent_as_number():
    assert load_cfg("ca-d-s12-227m.yaml", overrides=["optim.lr=1e-3"])["optim"]["lr"] == 1e-3


def _no_method(tmp_path):
    f = tmp_path / "base.yaml"
    f.write_text(yaml.safe_dump({"version": VERSION}), encoding="utf-8")
    return load_train_config([f])


def test_base_alone_loads_but_training_needs_method(tmp_path):
    cfg = _no_method(tmp_path)  # 評価がパスだけを読む
    assert cfg["ssl"]["method"] is None
    with pytest.raises(SystemExit, match="ssl.method"):
        make_trainer(cfg, tmp_path)


def test_engine_needs_method(tmp_path):
    from pathssl.train.engine import Engine

    with pytest.raises(SystemExit, match="ssl.method を与える"):
        Engine(_no_method(tmp_path), tmp_path, torch.device("cpu"))


def test_query_and_mask_of_current_form_override_method_defaults():
    import types

    from pathssl.methods.capi import CapiMethod

    cur = load_cfg("ca-d-s12-227m.yaml")
    assert CapiMethod(types.SimpleNamespace(cfg=cur)).query_rule() == ("first", "ceil", 0.05)
    cur["query"] = {"ratio": 0.2}  # 選び方と式を省けば手法の既定
    assert CapiMethod(types.SimpleNamespace(cfg=cur)).query_rule() == ("first", "ceil", 0.2)
    cur["mask"] = {"kind": "inverse", "mask_ratio": 0.5, "aspect": [0.5, 1.5]}
    assert CapiMethod(types.SimpleNamespace(cfg=cur)).mask_kind() == ("inverse", {"mask_ratio": 0.5, "aspect": (0.5, 1.5)})


@pytest.mark.parametrize("data, word", [
    ({"model": {"preset": "D12", "capi": True}}, "capi"),
    ({"model": {"preset": "D12", "pos": "rope"}}, "model.pos"),
    ({"ca": {"pred_pos": "capi_rope"}}, "ca.pred_pos"),
])
def test_current_form_takes_only_current_names(tmp_path, data, word):
    f = tmp_path / "base.yaml"
    f.write_text(yaml.safe_dump({"version": VERSION, "ssl": {"method": "ca"}, **data}), encoding="utf-8")
    with pytest.raises(ValueError, match=word):
        load_train_config([f])


def test_current_form_file_loads_with_defaults_and_is_checked(tmp_path):
    f = tmp_path / "base.yaml"
    f.write_text(yaml.safe_dump({"version": VERSION, "ssl": {"method": "dino"}}), encoding="utf-8")
    cfg = load_train_config([f])
    assert cfg["optim"] == defaults()["optim"] and cfg["ssl"]["method"] == "dino"
    g = tmp_path / "run.yaml"
    for data, word in (({"reg": {"sac": {"wieght": 1}}}, "reg.sac.wieght"),
                       ({"mask": {"kind": "inverse", "ratio": 0.5}}, "ratio"),
                       ({"mask": {"kind": "grid"}}, "mask.kind"),
                       ({"query": {"select": "last"}}, "query.select")):
        g.write_text(yaml.safe_dump(data), encoding="utf-8")
        with pytest.raises(ValueError, match=word):
            load_train_config([f, g])
    with pytest.raises(ValueError, match="query.ratio"):
        load_train_config([f], overrides=["query.ratio=1.5"])
    with pytest.raises(ConfigError):
        validate({"version": VERSION, "ssl": {"method": "dino"}, "extra": 1})


def test_local_config_next_to_base(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("", encoding="utf-8")
    assert local_file(base) is None
    (tmp_path / "base.local.yaml").write_text("", encoding="utf-8")
    assert local_file(base) == tmp_path / "base.local.yaml"


def test_run_info_records_code_state_and_both_configs(tmp_path):
    cfg, _ = G.family_config("ij_d12")
    tr = make_trainer(cfg, tmp_path, run_dir=tmp_path / "run")
    tr.write_run_info(cfg)
    info = json.loads((tmp_path / "run" / "run_info.json").read_text(encoding="utf-8"))
    if info["commit"] is None:  # git の作業ツリーの外の写しか，まだコミットのない作業ツリー
        assert info["diff_sha256"] is None
    else:
        assert len(info["commit"]) == 40 and isinstance(info["dirty"], bool) and len(info["diff_sha256"]) == 64
    assert info["config"]["ssl"]["method"] == "ijepa"
    assert info["config_current"]["version"] == VERSION and info["config_current"]["mask"]["kind"] == "multiblock"


def test_offload_destination_comes_from_local_paths(tmp_path):
    """古い full を逃がす先は log.offload と paths.offload（実行環境の場所），または log.offload_dir．"""
    cfg, _ = G.family_config("ca_d")
    assert cfg["log"]["offload"] is True and cfg["log"]["offload_dir"] is None
    tr = make_trainer(cfg, tmp_path, run_dir=tmp_path / "run")
    assert tr.offloader is None  # paths.offload が無ければ逃がさない
    for over in ({"paths": {**cfg["paths"], "offload": str(tmp_path / "off")}},
                 {"log": {**cfg["log"], "offload": False, "offload_dir": str(tmp_path / "off")}}):
        tr = make_trainer({**cfg, **over}, tmp_path, run_dir=tmp_path / "run")
        assert tr.offloader is not None and tr.offloader.dest == tmp_path / "off" / "run" / "ckpt"
    tr = make_trainer({**cfg, "log": {**cfg["log"], "offload": False},
                       "paths": {**cfg["paths"], "offload": str(tmp_path / "off")}}, tmp_path, run_dir=tmp_path / "run")
    assert tr.offloader is None
