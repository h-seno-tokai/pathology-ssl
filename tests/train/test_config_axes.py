"""設定の軸が本当に読まれること: 手法の既定と違う隠し方（``mask.kind`` と引数）と予測する位置（``query.select``，
``query.count``）を設定で与えると学習のエンジンがそれを使う．型の検査の範囲（le，ge，gt，choices，length）．
run_info の作業ツリーの状態．"""

from __future__ import annotations

import copy
import subprocess

import pytest
import torch

from pathssl.masking import MASKS, N_PRED, SELECTORS, register_mask, register_n_pred, register_selector
from pathssl.masking.blocks import inverse_block_masks, multiblock_masks
from pathssl.train.engine import code_state
from tests.support import golden as G
from tests.support.trainers import load_cfg, make_trainer, synthetic

CALLS: dict[str, list] = {"mask": [], "select": [], "count": []}

def _spy_inverse(rng, batch_size, grid, **args):
    CALLS["mask"].append(("test_spy_inverse", args))
    vis, hid = inverse_block_masks(rng, batch_size, grid=grid, **args)
    return {"vis": torch.from_numpy(vis), "hid": torch.from_numpy(hid)}


def _spy_multiblock(rng, batch_size, grid, **args):
    CALLS["mask"].append(("test_spy_multiblock", args))
    ctx, tgt = multiblock_masks(rng, batch_size, grid=grid, **args)
    return {"ctx": torch.from_numpy(ctx), "tgt": torch.from_numpy(tgt)}


def _spy_last(hid, n, **kw):
    CALLS["select"].append(n)
    return hid[:, -n:]


def _spy_two(n_hidden, ratio):
    CALLS["count"].append((n_hidden, ratio))
    return 2


@pytest.fixture(autouse=True, scope="module")
def _registered():
    """試験の中だけ，別の名前の隠し方・選び方・数の式を登録する（中身は既定のものと同じ．終わったら表から外す）．"""
    register_mask("test_spy_inverse", keys=("vis", "hid"), args=("mask_ratio", "aspect"))(_spy_inverse)
    register_mask("test_spy_multiblock", keys=("ctx", "tgt"),
                  args=("n_targets", "target_scale", "target_aspect", "context_scale", "min_context", "max_tries"))(
        _spy_multiblock)
    register_selector("test_spy_last")(_spy_last)
    register_n_pred("test_spy_two")(_spy_two)
    yield
    for table, name in ((MASKS, "test_spy_inverse"), (MASKS, "test_spy_multiblock"), (SELECTORS, "test_spy_last"),
                        (N_PRED, "test_spy_two")):
        table.pop(name)


def _step(cur, tmp_path):
    for v in CALLS.values():
        v.clear()
    with G.cpu_session():
        tr = make_trainer(cur, tmp_path)
        tr.train_step([synthetic(tr, tr.local_batch, seed=i) for i in range(tr.accum)])
    return tr


@pytest.mark.parametrize("family", ["ca_d"])
def test_capi_type_uses_the_configured_mask_and_query(tmp_path, family):
    cfg, _ = G.family_config(family)
    cur = copy.deepcopy(cfg)
    cur["mask"] = {"kind": "test_spy_inverse", "mask_ratio": 0.5}
    cur["query"] = {"select": "test_spy_last", "count": "test_spy_two", "ratio": 0.3}
    tr = _step(cur, tmp_path)
    assert tr.mask_kind() == ("test_spy_inverse", {"mask_ratio": 0.5})
    assert CALLS["mask"] and all(c == ("test_spy_inverse", {"mask_ratio": 0.5}) for c in CALLS["mask"])
    assert CALLS["count"] and all(r == 0.3 for _, r in CALLS["count"])
    assert CALLS["select"] and all(n == 2 for n in CALLS["select"])


def test_ijepa_uses_the_configured_mask(tmp_path):
    cfg, _ = G.family_config("ij_d12")
    cur = copy.deepcopy(cfg)
    cur["mask"] = {**cur["mask"], "kind": "test_spy_multiblock", "n_targets": 3}
    _step(cur, tmp_path)
    assert CALLS["mask"]
    for name, args in CALLS["mask"]:
        assert name == "test_spy_multiblock" and args["n_targets"] == 3 and isinstance(args["target_scale"], tuple)


@pytest.mark.parametrize("files, override, word", [
    (("ca-d-s12-227m.yaml",), "optim.warmup=1.5", "optim.warmup は 1 以下"),  # le
    (("ca-d-s12-227m.yaml",), "optim.accum_steps=0", "optim.accum_steps は 1 以上"),  # ge
    (("ca-d-s12-227m.yaml",), "optim.lr=0", "optim.lr は 0 より大きい"),  # gt
    (("ca-d-s12-227m.yaml",), "optim.ema_schedule=exp", "optim.ema_schedule は cosine か linear か lr"),  # choices
    (("ca-d-s12-227m.yaml",), "optim.betas=[0.9]", "optim.betas は 2 個の列"),  # length
])
def test_value_ranges_stop(files, override, word):
    load_cfg(*files)  # 範囲の中の値は通る
    with pytest.raises(ValueError, match=word):
        load_cfg(*files, overrides=[override])


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def test_code_state_hashes_the_working_tree_diff(tmp_path):
    assert code_state(tmp_path)["repo"] is None and code_state(tmp_path)["diff_sha256"] is None
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "test")
    (tmp_path / "a.txt").write_text("1\n", encoding="utf-8")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "a")
    clean = code_state(tmp_path)
    assert clean["repo"] == tmp_path.resolve() and len(clean["commit"]) == 40 and clean["dirty"] is False
    (tmp_path / "a.txt").write_text("2\n", encoding="utf-8")
    dirty = code_state(tmp_path)
    assert dirty["dirty"] is True and dirty["commit"] == clean["commit"]
    assert len(dirty["diff_sha256"]) == 64 and dirty["diff_sha256"] != clean["diff_sha256"]
    (tmp_path / "a.txt").write_text("3\n", encoding="utf-8")
    assert code_state(tmp_path)["diff_sha256"] not in (clean["diff_sha256"], dirty["diff_sha256"])


def test_official_capi_choices_from_the_config(tmp_path):
    """公開コードの式を設定で選べる: 隠し方 inverse_capi，予測する数 int，予定 optim.schedule: capi（EMA は cosine の
    momentum の形），model.drop_path 0.2 が encoder と predictor の両方に入る．既定（default，inverse，ceil）は変えない．"""
    from pathssl.train.engine import CapiSchedules, Schedules

    cfg, _ = G.family_config("ca_d")
    cur = copy.deepcopy(cfg)
    assert cur["optim"]["schedule"] == "default" and cur["mask"]["kind"] == "inverse" and cur["query"]["count"] == "ceil"
    tr = make_trainer(cur, tmp_path)
    assert type(tr.sched) is Schedules
    cur["mask"] = {"kind": "inverse_capi", "mask_ratio": 0.65, "roll": True}
    cur["query"] = {**cur["query"], "count": "int"}
    cur["optim"] = {**cur["optim"], "schedule": "capi", "ema_schedule": "cosine", "ema": [0.999, 1.0],
                    "ema_warmup_start": 1.0, "warmup": 0.25}
    cur["model"] = {**cur["model"], "drop_path": 0.2}
    tr = _step(cur, tmp_path)
    s = tr.sched
    assert type(s) is CapiSchedules and s.warmup >= 2
    assert s.at(s.warmup - 1)["lr"] == s.lr  # 公開コードは warmup − 1 回目に最大に達する
    assert s.at(0)["ema"] == 1.0 and s.at(s.warmup - 1)["ema"] == 0.999 and s.at(s.total)["ema"] == 1.0
    assert tr.mask_kind() == ("inverse_capi", {"mask_ratio": 0.65, "roll": True})
    assert {b.drop_path for b in tr.student.backbone.blocks} == {0.2}
    assert {b.drop_path for b in tr.student.predictor.blocks} == {0.2}
    with pytest.raises(ValueError, match="cosine か lr"):
        cur["optim"] = {**cur["optim"], "ema_schedule": "linear"}
        make_trainer(cur, tmp_path)
