"""GPU ごとの枚数が不揃いのデータ並列（``supports_uneven``）の試験．

1. KDE: 枚数が不揃いの 3 プロセス（gloo）で，各プロセスの損失に loss_scale（枚数 × GPU の数 / バッチ）をかけて逆伝播し
   勾配を GPU の数で平均したものが，1 プロセスで全体の KDE を逆伝播した勾配と同じ．
2. 設定: ``data.workers_total`` の既定は null（GPU ごとの workers）．
"""

from __future__ import annotations

import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SIZES = [4, 4, 3]


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _kde_rank(rank: int, port: int, q) -> None:
    from pathssl.ssl.losses import kde_loss

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=len(SIZES))
    b = sum(SIZES)
    torch.manual_seed(0)
    w = torch.randn(8, 5, requires_grad=True)
    x = torch.randn(b, 8)
    s = sum(SIZES[:rank])
    loss = kde_loss(x[s:s + SIZES[rank]] @ w, 5.0, sizes=SIZES) * (SIZES[rank] * len(SIZES) / b)
    loss.backward()
    g = w.grad.clone()
    dist.all_reduce(g)
    g /= len(SIZES)
    dist.destroy_process_group()
    if rank == 0:
        w2 = w.detach().clone().requires_grad_(True)
        kde_loss(x @ w2, 5.0).backward()
        q.put((g - w2.grad).abs().max().item())


def test_kde_uneven_matches_single_process():
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    port = _port()
    ps = [ctx.Process(target=_kde_rank, args=(r, port, q)) for r in range(len(SIZES))]
    for p in ps:
        p.start()
    for p in ps:
        p.join(120)
    assert all(p.exitcode == 0 for p in ps)
    assert q.get() < 1e-6


def test_workers_total_default_null():
    from pathssl.train.schema import DataConfig

    assert DataConfig().workers_total is None


def test_own_worker_ids_match_stream_numbering():
    from pathssl.train.engine import own_worker_ids

    # workers_total=8 を 3 GPU に 3・3・2（TrainStream の g = worker_base + wid）
    assert [own_worker_ids(r, n, b) for r, n, b in ((0, 3, 0), (1, 3, 3), (2, 2, 6))] == [{0, 1, 2}, {3, 4, 5}, {6, 7}]
    # GPU ごとの workers（g = rank * nw + wid），ワーカー 0 は主のプロセスの 1 つ（g = rank）
    assert own_worker_ids(1, 4, None) == {4, 5, 6, 7}
    assert own_worker_ids(2, 0, None) == {2}


def test_save_merges_only_own_workers_after_resume():
    """再開した後は，どの GPU もチェックポイントの全ワーカーの状態を持つ．保存で集めるとき，ほかの GPU の古い状態が
    新しい状態を上書きしない．"""
    from pathssl.train.engine import own_worker_ids

    own = [own_worker_ids(r, n, b) for r, n, b in ((0, 3, 0), (1, 3, 3), (2, 2, 6))]
    gathered = []
    for o in own:
        states = {g: "ckpt" for g in range(8)}  # load で全部入る
        states.update({g: "fresh" for g in o})  # 自分のワーカーだけ進む
        gathered.append({k: v for k, v in states.items() if k in o})  # engine.save と同じ選び方
    merged = {k: v for d in gathered for k, v in d.items()}
    assert merged == {g: "fresh" for g in range(8)}


def test_local_batch_sizes():
    from pathssl.train.engine import local_batch_sizes, worker_split

    assert worker_split(8, 3) == [3, 3, 2] and worker_split(12, 2) == [6, 6]
    # ワーカーの数に比例（どのワーカーも 1 回の更新で 32 枚）
    assert local_batch_sizes(256, 3, 1, 8) == [96, 96, 64]
    # 与えないときは等分，余りは若い GPU へ
    assert local_batch_sizes(256, 3, 1, None) == [86, 85, 85]
    # 揃う場合は前と同じ
    assert local_batch_sizes(256, 2, 1, None) == [128, 128] == local_batch_sizes(256, 2, 1, 12)
    assert local_batch_sizes(2048, 8, 2, None) == [128] * 8
    import pytest

    with pytest.raises(ValueError, match="比例"):
        local_batch_sizes(256, 3, 1, 7)  # 3・2・2 では 256 を割り切れない
