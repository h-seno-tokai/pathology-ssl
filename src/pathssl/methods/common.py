"""手法と学習のエンジンが共有する小さい部品（乱数の種，数え上げ，RankMe，GPU のメモリ）．"""

from __future__ import annotations

import torch
from torch import Tensor


def _seed(*parts: int) -> int:
    """整数の列から決まる乱数の種（FNV の形）．"""
    h = 1469598103934665603
    for p in parts:
        h = ((h ^ (int(p) & 0xFFFFFFFFFFFF)) * 1099511628211) % (1 << 63)
    return h


def count(idx: Tensor, n: int) -> Tensor:
    """0..n-1 の値の個数（bincount と違い GPU を待たない）．"""
    idx = idx.reshape(-1)
    return torch.zeros(n, dtype=torch.long, device=idx.device).index_add_(0, idx, torch.ones_like(idx))


def _rankme(z: Tensor) -> Tensor:
    s = torch.linalg.svdvals(z.float())
    p = s / s.sum() + 1e-12
    return torch.exp(-(p * p.log()).sum())


def gpu_mem_gib(device: torch.device) -> float:
    """学習の始めからの GPU のメモリの最大（GiB．CPU では 0）．"""
    return torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else 0.0
