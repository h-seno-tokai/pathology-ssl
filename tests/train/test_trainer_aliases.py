"""学習器の別名（``pathssl.train.trainer.Trainer``，``pathssl.train.jepa.JEPATrainer``）は学習のエンジンで，自分の系統の
設定だけを受ける．エンジンと手法の属性の名前は重ならない．"""

from __future__ import annotations

import pytest
import torch

from pathssl.train.engine import Engine
from pathssl.train.jepa import JEPATrainer
from pathssl.train.trainer import Trainer
from tests.support import golden as G


@pytest.mark.parametrize("cls, name", [(Trainer, "di_d12"), (JEPATrainer, "ij_d12"), (JEPATrainer, "ca_d")])
def test_alias_builds_its_family(tmp_path, cls, name):
    cfg, _ = G.family_config(name)
    tr = cls(cfg, tmp_path, torch.device("cpu"))
    assert isinstance(tr, Engine)


@pytest.mark.parametrize("cls, name", [(Trainer, "ij_d12"), (Trainer, "ca_d"), (JEPATrainer, "di_d12")])
def test_alias_rejects_other_family(tmp_path, cls, name):
    cfg, _ = G.family_config(name)
    with pytest.raises(ValueError, match="設定だけ"):
        cls(cfg, tmp_path, torch.device("cpu"))


def test_jepa_module_does_not_reexport_inputs():
    import pathssl.train.jepa as J

    for name in ("single_view", "PhotoSpec"):
        assert not hasattr(J, name)  # 差し替えても手法に効かない名前は置かない


def test_engine_rejects_method_attribute_that_shadows_engine(tmp_path):
    from pathssl.methods.ijepa import IJepaMethod

    class Shadow(IJepaMethod):
        def build(self):
            self.n_groups = {}  # エンジンの属性と同じ名前
            return super().build()

    cfg, _ = G.family_config("ij_d12")
    with pytest.raises(TypeError, match="重なる"):
        Engine(cfg, tmp_path, torch.device("cpu"), method=Shadow)
