"""データ: 表から計算したタイルの位置，予約の読み飛ばし，再開，評価のタイルの選び方（合成のシャードで確かめる）．"""

import numpy as np
import pandas as pd
import pytest
import torch

from pathssl.eval.features import pick_tiles
from pathssl.train.data import (MAGCODES, TileReader, TrainStream, build_shard_index, load_slide_table,
                               read_reserved)
from tests.support.streams import make_dataset


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds")
    return root, make_dataset(root)


def test_slide_table(dataset):
    root, _ = dataset
    t = load_slide_table(root)
    assert list(t.project_names) == ["BRCA", "KIRC"]
    assert t.institution_names == ["A", "B", "C"]
    assert t.bank.tolist() == [False, False, False, True]
    assert read_reserved(root / "reserved.csv") == {"s0"}


def test_offsets_read_exact_bytes(dataset):
    root, payload = dataset
    t = load_slide_table(root)
    for m in MAGCODES:
        idx = build_shard_index(root, "pretrain", m, t)
        keys = pd.read_parquet(root / "tiles" / "pretrain" / m / "b000.parquet")["key"].tolist()
        reader = TileReader(idx)
        assert [reader.read(r) for r in range(len(keys))] == [payload[k] for k in keys]
        reader.close()


def _stream(root, start=None):
    t = load_slide_table(root)
    idx = [build_shard_index(root, "pretrain", m, t) for m in MAGCODES]
    exclude = np.zeros(len(t), dtype=bool)
    exclude[t.index["s0"]] = True
    return t, TrainStream(idx, [0.2, 0.4, 0.2, 0.2], exclude, batch_size=6, seed=3, start=start)


def test_stream_skips_reserved_and_resumes(dataset):
    root, _ = dataset
    t, stream = _stream(root)
    it = iter(stream)
    batches = [next(it) for _ in range(5)]
    for b in batches:
        assert t.index["s0"] not in b["slide"].tolist()
        assert b["img"].shape == (6, 3, 32, 32) and b["masks"].shape == (6, 2, 196)
    _, resumed = _stream(root, start={0: batches[1]["state"]})
    it2 = iter(resumed)
    for b in batches[2:]:
        r = next(it2)
        assert torch.equal(r["img"], b["img"]) and torch.equal(r["slide"], b["slide"])
        assert torch.equal(r["mag"], b["mag"]) and torch.equal(r["masks"], b["masks"])


def test_pick_tiles_is_deterministic(dataset):
    root, _ = dataset
    t = load_slide_table(root)
    idx = build_shard_index(root, "pretrain", "m050", t)
    a = pick_tiles(idx, [1, 2], n=3, seed=0)
    assert np.array_equal(a, pick_tiles(idx, [1, 2], n=3, seed=0))
    assert len(a) == 6 and set(idx.slide[a].tolist()) == {1, 2}
