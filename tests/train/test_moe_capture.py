"""JEPA の系統（I-JEPA，CA，CJ）は，活性化を再計算しても MoE の振り分けの記録を回ごとに 1 つだけ数える（backward の中の
再計算が足す記録を，偏りの更新と負荷の記録に入れない）．記録を 2 倍にしても割合は変わらないので，回帰の基準では見えない．"""

from __future__ import annotations

import pytest

import pathssl.methods.regularizers.moe_aux as MA
from tests.support import golden as G
from tests.support.trainers import load_cfg, make_trainer, synthetic

CASES = {
    "ij_m12": ("optim.grad_checkpointing=true",),
    "ca_m": ("optim.grad_checkpointing=true",),
}


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("accum", [1, 2])
def test_recomputation_adds_no_route_records(monkeypatch, tmp_path, name, accum):
    _, over = G.family_config(name)
    cfg = load_cfg(*G.FAMILIES[name].files, overrides=(*over, *CASES[name], f"optim.accum_steps={accum}"))
    tr = make_trainer(cfg, tmp_path, "cpu", run_dir=tmp_path / "run")
    assert tr.student.backbone.checkpoint_blocks  # 再計算が効いている
    seen = []
    orig = MA.MoEAux.restore

    def restore(self, caps):
        seen.append([[r.grad for r in c] for c in caps])
        return orig(self, caps)

    monkeypatch.setattr(MA.MoEAux, "restore", restore)
    with G.cpu_session():
        tr.train_step([synthetic(tr, tr.local_batch, seed=i) for i in range(tr.accum)])
    assert len(seen) == 1 and seen[0]
    for recs in seen[0]:
        assert recs == [True] * accum  # 回ごとに student の forward の 1 つ
