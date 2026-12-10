"""学習のエンジンのデータ並列（CPU の gloo，2 プロセス）: CA（ca_d，勾配の蓄積 2）を 2 回更新すると，2 つのプロセスの
重みが同じで，全体のバッチを 1 プロセスで更新したものと近い（切り出しは固定．位置の組は更新の番号だけで決まる）．"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp

FAMILY, ACCUM, BATCH = "ca_d", 2, 8


def _fixed_view(img, spec, g, color=True, photo=None):
    x = img[:, :, :spec.global_size, :spec.global_size].float().div(255.0).sub(0.5)
    return x, x


def _make(world: int, rank: int, root: Path):
    from tests.support import golden as G
    from tests.support.trainers import load_cfg

    fam = G.FAMILIES[FAMILY]
    over = [*G.shrink_overrides(load_cfg(*fam.files)), *G.CPU_OVERRIDES, *G.CPU_OVERRIDES_CA, *fam.extra,
            f"optim.accum_steps={ACCUM}"]
    cfg = load_cfg(*fam.files, overrides=over)
    from pathssl.train.__main__ import _trainer_class

    tr = _trainer_class(cfg)(cfg, root / f"r{rank}", torch.device("cpu"), rank, world)
    tr._lookups = {k: torch.zeros(1, dtype=torch.long) for k in ("project", "organ", "institution")}
    tr.n_groups = {"project": 1, "organ": 1, "institution": 1, "mag": 4}
    tr.rec.add = lambda k, v: None
    tr.rec.add_table = lambda k, v: None
    return tr


def _full(tr, step: int) -> dict:
    import numpy as np

    b = tr.synthetic_batch(BATCH, torch.Generator().manual_seed(100 + step), np.random.default_rng(100 + step))
    b["worker"], b["state"] = 0, {}
    return b


def _split(batch: dict, parts: int, idx: int) -> dict:
    n = batch["img"].shape[0] // parts
    return {k: (v[idx * n:(idx + 1) * n] if torch.is_tensor(v) and v.dim() and v.shape[0] == batch["img"].shape[0] else v)
            for k, v in batch.items()}


def _state(tr) -> dict[str, torch.Tensor]:
    out = {f"s.{k}": v for k, v in tr.student.state_dict().items()}
    out.update({f"t.{k}": v for k, v in tr.teacher.state_dict().items()})
    out.update({f"c.{k}": v for k, v in tr.algo.clustering.state_dict().items()})
    return {k: v.detach().clone() for k, v in out.items()}


def _worker(rank: int, world: int, init: str, out: str) -> None:
    import torch.distributed as dist

    import pathssl.methods.capi as C

    torch.set_num_threads(1)
    C.single_view = _fixed_view  # 子のプロセスの中だけ
    dist.init_process_group("gloo", init_method=f"file://{init}", rank=rank, world_size=world)
    with tempfile.TemporaryDirectory() as tmp:
        tr = _make(world, rank, Path(tmp))
        for step in range(2):
            mine = _split(_full(tr, step), world, rank)
            tr.train_step([_split(mine, ACCUM, i) for i in range(ACCUM)])
        torch.save(_state(tr), os.path.join(out, f"r{rank}.pt"))
    dist.destroy_process_group()


@pytest.mark.dist
@pytest.mark.slow
def test_data_parallel_matches_single_process(tmp_path, monkeypatch):
    import pathssl.methods.capi as C

    monkeypatch.setattr(C, "single_view", _fixed_view)
    mp.spawn(_worker, args=(2, str(tmp_path / "init"), str(tmp_path)), nprocs=2)
    got = [torch.load(tmp_path / f"r{r}.pt") for r in range(2)]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        ref = _make(1, 0, tmp_path / "single")
        for step in range(2):
            full = _full(ref, step)
            ref.train_step([_split(full, ACCUM, i) for i in range(ACCUM)])
    finally:
        torch.set_num_threads(threads)
    want = _state(ref)
    for k in want:
        assert torch.equal(got[0][k], got[1][k]), f"2 つのプロセスの {k} が違う"
        torch.testing.assert_close(got[0][k], want[k], rtol=0, atol=1e-6, msg=k)
