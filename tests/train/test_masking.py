"""隠し方の登録の表（pathssl.masking）: 表の中身，知らない名前と引数，手法の要るキーとの組の検査，予測する位置の選び方，
ワーカーに渡せること，依存の向き．値そのものは tests/golden/test_masks.py が回帰の基準と比べる．"""

from __future__ import annotations

import pickle
import subprocess
import sys

import numpy as np
import pytest
import torch

from pathssl.masking import MASKS, N_PRED, check_masks, make_masks, n_pred, select_queries
from tests.support import golden as G
from tests.support.trainers import load_cfg, make_trainer


def test_registered_kinds_keys_and_args():
    got = {k: (v.keys, v.args) for k, v in MASKS.items()}
    assert got == {
        "ibot": (("masks",), ("prob", "ratio")),
        "ibot_squares": (("masks",), ("prob", "mask_ratio", "block_size", "roll")),
        "multiblock": (("ctx", "tgt"), ("n_targets", "target_scale", "target_aspect", "context_scale", "min_context",
                                        "max_tries")),
        "inverse": (("vis", "hid"), ("mask_ratio", "aspect")),
        "inverse_capi": (("vis", "hid"), ("mask_ratio", "aspect", "roll")),  # CAPI の公開コードの形
        "random_squares": (("vis", "hid"), ("mask_ratio", "block_size", "roll")),  # SimMIM の無作為の塊＋roll
        "checkerboard": (("vis", "hid"), ("mask_ratio", "roll")),  # 市松（roll は false だけ）
        "beit": (("vis", "hid"), ("mask_ratio", "roll")),  # BEiT 型の長方形でちょうどの枚数＋roll
    }
    assert set(N_PRED) == {"ceil", "int"}


def test_unknown_kind_and_args_stop():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="不明"):
        make_masks("random", {}, rng, 2, 14)
    with pytest.raises(ValueError, match="受け取らない"):
        make_masks("inverse", {"mask_ratio": 0.5, "n_targets": 4}, rng, 2, 14)
    with pytest.raises(ValueError, match="受け取らない"):
        check_masks("ibot", {"mask_ratio": 0.5}, ("masks",))
    with pytest.raises(ValueError, match="返さない"):
        check_masks("multiblock", {}, ("vis", "hid"))
    assert check_masks("inverse", {"mask_ratio": 0.5}, ("vis", "hid")).name == "inverse"


@pytest.mark.parametrize("family,wrong", [("ca_d", ("multiblock", {})), ("ij_d12", ("inverse", {"mask_ratio": 0.5})),
                                          ("di_d12", ("inverse", {"mask_ratio": 0.5}))])
def test_trainer_stops_on_mask_that_lacks_the_method_keys(tmp_path, monkeypatch, family, wrong):
    import pathssl.methods.capi as C
    import pathssl.methods.dino as D
    import pathssl.methods.ijepa as IJ

    cfg, _ = G.family_config(family)
    cls = {"ca": C.CapiMethod, "ijepa": IJ.IJepaMethod, "dino": D.DinoMethod}[cfg["ssl"]["method"]]
    tr = make_trainer(cfg, tmp_path)  # 今の組は通る
    kind, _ = tr.mask_kind()
    assert kind == {"ca": "inverse", "ijepa": "multiblock", "dino": "ibot"}[cfg["ssl"]["method"]]
    monkeypatch.setattr(cls, "mask_kind", lambda self: wrong)
    with pytest.raises(ValueError, match="返さない"):
        make_trainer(cfg, tmp_path)


def test_method_mask_args_come_from_the_current_keys():
    cfg = load_cfg("ca-d-s12-227m.yaml", overrides=["mask.mask_ratio=0.4"])
    import types

    from pathssl.methods.capi import CapiMethod
    from pathssl.methods.ijepa import IJepaMethod

    assert CapiMethod(types.SimpleNamespace(cfg=cfg)).mask_kind() == ("inverse", {"mask_ratio": 0.4})
    cfg = load_cfg("ij-d12.yaml", overrides=["mask.n_targets=3"])
    kind, args = IJepaMethod(types.SimpleNamespace(cfg=cfg)).mask_kind()
    assert kind == "multiblock" and args["n_targets"] == 3 and isinstance(args["target_scale"], tuple)


def test_query_selection_and_counts():
    g = torch.Generator().manual_seed(0)
    hid = torch.stack([torch.randperm(49, generator=g)[:30] for _ in range(4)])
    assert torch.equal(select_queries("first", hid, 5), hid[:, :5])
    assert [n_pred("ceil", 127, 0.05), n_pred("int", 127, 0.05)] == [7, 6]
    assert n_pred("ceil", 3, 0.01) == 1 and n_pred("ceil", 3, 2.0) == 3
    with pytest.raises(ValueError, match="不明"):
        select_queries("last", hid, 2)
    with pytest.raises(ValueError, match="不明"):
        n_pred("round", 10, 0.1)


@pytest.mark.parametrize("workers", [0, 2])
def test_setup_data_passes_grid_and_mask_args_to_the_stream(tmp_path, workers):
    """学習器の setup_data は，backbone の格子と手法の隠し方の名前・引数を TrainStream に渡す（格子 16，mask_ratio 0.5）．"""
    from tests.support.streams import make_dataset

    root = tmp_path / "ds"
    root.mkdir()
    make_dataset(root)
    cfg = load_cfg(*G.FAMILIES["ca_d"].files, overrides=[
        *_small_ca(), "model.patch=8", "model.img_size=128", "augment.global_size=128", "mask.mask_ratio=0.5",
        "ca.sk_groups=16", f"paths.data_root={root}", f"paths.reserved={root / 'reserved.csv'}",
        f"data.workers={workers}", "paths.probe=null"])
    tr = make_trainer(cfg, tmp_path)
    assert tr.spec.grid == 16 and tr.mask_kind() == ("inverse", {"mask_ratio": 0.5})
    tr.setup_data()
    batch = next(iter(tr.loader))
    g = int(batch["worker"])
    want = make_masks("inverse", {"mask_ratio": 0.5}, np.random.default_rng([tr.seed, g, 2]), tr.local_batch, 16)
    assert torch.equal(batch["vis"], want["vis"]) and torch.equal(batch["hid"], want["hid"])
    assert batch["vis"].shape[1] + batch["hid"].shape[1] == 256


def _small_ca() -> list[str]:
    """golden の ca_d の系統の小さくする上書き．"""
    return G.shrink_overrides(load_cfg(*G.FAMILIES["ca_d"].files)) + list(G.CPU_OVERRIDES) + list(G.CPU_OVERRIDES_CA)


def test_registry_can_be_sent_to_workers():
    for mk in MASKS.values():
        assert pickle.loads(pickle.dumps(mk)) == mk


def test_masking_imports_only_numpy_and_torch():
    code = ("import sys, pathssl.masking; "
            "bad = sorted(m for m in sys.modules if m.startswith('pathssl.') and not m.startswith('pathssl.masking')); "
            "assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_capi_method_rejects_ctx_weights(tmp_path):
    """C-JEPA の VICReg（jepa.ctx_*_weight）は ijepa だけ．CAPI 型の手法は作るときに止める．"""
    from tests.support.trainers import build_trainer

    cfg = load_cfg(*G.FAMILIES["ca_d"].files, overrides=[*_small_ca(), "reg.vicreg.ctx_var_weight=0.025"])
    with pytest.raises(ValueError, match="ijepa だけ（capi）"):
        build_trainer(cfg, tmp_path)
