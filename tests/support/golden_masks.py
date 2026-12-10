"""隠し方の回帰の基準（``tests/golden/masks.json``）を作り，比べる部品．

1. 隠し方の生成器（``pathssl.train.data.make_masks``）を，名前と引数と格子の組ごとに固定の種から
   5 回呼んだバッチのキーごとの値．
2. 合成のシャードの ``TrainStream`` を ``DataLoader(num_workers=2)`` で読んだ最初の 6 バッチ（ワーカーの番号，隠し方，画像，
   倍率，スライド，再開の状態の mask_rng）と，最初の 2 バッチの状態から再開した次の 4 バッチ．

値は ``tests.support.golden.digest`` の要約（ハッシュ）．環境によらず同じはず（numpy の乱数と整数の演算だけ）なので，
ビット単位で比べる．
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from tests.support.golden import GOLDEN_DIR, digest
from tests.support.streams import make_dataset

MASKS_FILE = GOLDEN_DIR / "masks.json"
MB = {"n_targets": 4, "target_scale": (0.15, 0.2), "target_aspect": (0.75, 1.5), "context_scale": (0.85, 1.0)}
# (名前，引数，格子，枚数)
CASES = {
    "ibot_g14": ("ibot", {}, 14, 5),
    "ibot_g7": ("ibot", {}, 7, 3),
    "multiblock_g14": ("multiblock", MB, 14, 5),
    "multiblock_g16": ("multiblock", {**MB, "n_targets": 2}, 16, 4),
    "inverse_g14": ("inverse", {"mask_ratio": 0.65}, 14, 5),
    "inverse_g16": ("inverse", {"mask_ratio": 0.65}, 16, 5),
    "inverse_g8_r05": ("inverse", {"mask_ratio": 0.5}, 8, 6),
}
# ストリームの組: 名前 → (隠し方，引数，格子)
STREAMS = {"ibot": ("ibot", {}, 14), "multiblock": ("multiblock", MB, 14), "inverse": ("inverse", {"mask_ratio": 0.65}, 14),
           # 格子 16 と既定でない引数（学習器から TrainStream に届く値が生成器に渡ることを捕まえる）
           "ibot_g16": ("ibot", {}, 16),
           "multiblock_g16_t2": ("multiblock", {**MB, "n_targets": 2, "target_scale": (0.1, 0.15)}, 16),
           "inverse_g16_r05": ("inverse", {"mask_ratio": 0.5}, 16)}
N_SEEDS = 5


def _state_sha(st: dict) -> str:
    return hashlib.sha256(json.dumps(st, sort_keys=True, default=str).encode()).hexdigest()[:24]


def generator_records() -> dict:
    from pathssl.train.data import make_masks

    out = {}
    for name, (kind, args, grid, b) in CASES.items():
        rows = []
        for seed in range(N_SEEDS):
            rng = np.random.default_rng([seed, 7])
            got = make_masks(kind, dict(args), rng, b, grid)
            rows.append({k: digest(v) for k, v in sorted(got.items())} | {"rng": _state_sha(rng.bit_generator.state)})
        out[name] = rows
    return out


def _batch(b: dict) -> dict:
    keep = {k: digest(v) for k, v in sorted(b.items()) if isinstance(v, torch.Tensor)}
    keep["worker"] = int(b["worker"])
    keep["mask_rng"] = _state_sha(b["state"]["mask_rng"])
    keep["batches"] = int(b["state"]["batches"])
    return keep


def stream_records() -> dict:
    from torch.utils.data import DataLoader

    from pathssl.train.data import MAGCODES, TrainStream, build_shard_index, load_slide_table

    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_dataset(root)
        t = load_slide_table(root)
        idx = [build_shard_index(root, "pretrain", m, t) for m in MAGCODES]
        exclude = np.zeros(len(t), dtype=bool)
        exclude[t.index["s0"]] = True

        def stream(kind, args, grid, start=None):
            return TrainStream(idx, [0.2, 0.4, 0.2, 0.2], exclude, batch_size=3, seed=5, mask_grid=grid, start=start,
                               mask_kind=kind, mask_args=dict(args))

        for name, (kind, args, grid) in STREAMS.items():
            it = iter(DataLoader(stream(kind, args, grid), batch_size=None, num_workers=2))
            first = [next(it) for _ in range(6)]
            del it
            start = {int(b["worker"]): b["state"] for b in first[:2]}
            it = iter(DataLoader(stream(kind, args, grid, start), batch_size=None, num_workers=2))
            resumed = [next(it) for _ in range(4)]
            del it
            out[name] = {"first": [_batch(b) for b in first], "resumed": [_batch(b) for b in resumed]}
    return out


def record() -> dict:
    return {"generators": generator_records(), "streams": stream_records()}
