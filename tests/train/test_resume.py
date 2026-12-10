"""保存と再開（CPU）: 2 回の更新の後に full を保存し，新しい学習器に読んで続けた 2 回が，止めずに 4 回回したものと重み・
クラスタリング・optimizer の状態・記録まで同じ．teacher の保存のキーも確かめる．"""

from __future__ import annotations


import pytest
import torch

from tests.support import golden as G
from tests.support.trainers import algo_of, capture_records, make_trainer, synthetic

# 系統 → teacher の保存のキー（step，samples，config のほか）
FAMILIES = {
    "ca_d": {"teacher", "clustering"},
    "ca_m": {"teacher", "clustering"},
    "ca_d_rope": {"teacher", "clustering"},  # drop_path（全体の乱数）を含む
    "di_d12": {"teacher", "dino_center", "ibot_center"},
    "di_r18": {"teacher", "dino_center", "ibot_center"},
    "ij_d12": {"teacher"},
}


def _batches(tr, step: int) -> list[dict]:
    return [synthetic(tr, tr.local_batch, seed=100 * step + i) for i in range(tr.accum)]


def _state(tr) -> dict[str, torch.Tensor]:
    m = algo_of(tr)
    out = {f"student.{k}": v for k, v in tr.student.state_dict().items()}
    out.update({f"teacher.{k}": v for k, v in tr.teacher.state_dict().items()})
    cl = getattr(m, "clustering", None)
    if cl is not None:
        out.update({f"clustering.{k}": v for k, v in cl.state_dict().items()})
    for k in ("dino_center", "ibot_center"):
        c = getattr(m, k, None)
        if c is not None:
            out[k] = c.center
    for i, st in enumerate(tr.opt.state_dict()["state"].values()):
        for k, v in st.items():
            out[f"opt.{i}.{k}"] = v
    return {k: v.detach().cpu().clone() for k, v in out.items() if torch.is_tensor(v)}


def _run(tr, steps) -> list[tuple[dict, dict]]:
    out = []
    for s in steps:
        scalars, tables = capture_records(tr)
        tr.train_step(_batches(tr, s))
        out.append((scalars, tables))
    return out


@pytest.mark.slow
@pytest.mark.parametrize("family", list(FAMILIES))
def test_resume_matches_uninterrupted(family, tmp_path):
    cfg, _ = G.family_config(family)
    # 全体の乱数（drop_path など）を使うので，学習器ごとに順に回す（作るときに乱数の種をそろえる）
    with G.cpu_session():
        logs = {}
        a = make_trainer(cfg, tmp_path, run_dir=tmp_path / "a")
        logs["a"] = _run(a, range(4))[2:]
        b = make_trainer(cfg, tmp_path, run_dir=tmp_path / "b")
        _run(b, range(2))
        b.save("full")
        b.save("teacher")
        (full,) = (tmp_path / "b" / "ckpt").glob("full_*.pt")
        (teacher,) = (tmp_path / "b" / "ckpt").glob("teacher_*.pt")
        d = torch.load(teacher, map_location="cpu", weights_only=False)
        assert set(d) == {"step", "samples", "config"} | FAMILIES[family]
        c = make_trainer(cfg, tmp_path, run_dir=tmp_path / "c")
        c.load(full)
        assert c.step == 2
        logs["c"] = _run(c, range(2, 4))
    sa, sc = _state(a), _state(c)
    assert set(sa) == set(sc)
    bad = [k for k in sa if not torch.equal(sa[k], sc[k])]
    assert not bad, f"{family}: 再開した後の状態が違う {bad[:10]}"
    for (s1, t1), (s2, t2) in zip(logs["a"], logs["c"]):
        assert list(s1) == list(s2) and list(t1) == list(t2)
        for k in s1:
            assert all(torch.equal(x, y) for x, y in zip(s1[k], s2[k])), k
        for k in t1:
            assert all(torch.equal(x, y) for x, y in zip(t1[k], t2[k])), k
