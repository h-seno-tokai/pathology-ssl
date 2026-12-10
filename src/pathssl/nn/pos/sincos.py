"""固定の 2 次元 sin-cos の位置埋め込み（I-JEPA の予測器と，CAPI 型の predictor の足す型の位置
``pathssl.ssl.cross_pos``）．既定の経路（``pathssl.nn.pos.rope2d``）では使わない．"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def sincos_2d(dim: int, grid: int) -> Tensor:
    """grid × grid の格子の固定の位置埋め込み (grid², dim)．前半の dim/2 に行の座標，後半に列の座標の sin と cos を入れる．"""
    if dim % 4:
        raise ValueError(f"sin-cos の位置埋め込みの次元は 4 の倍数: {dim}")
    q = dim // 4
    omega = 1.0 / 10000 ** (torch.arange(q, dtype=torch.float64) / q)
    coord = torch.arange(grid, dtype=torch.float64)
    rows, cols = torch.meshgrid(coord, coord, indexing="ij")

    def enc(c: Tensor) -> Tensor:
        a = c.reshape(-1, 1) * omega
        return torch.cat([a.sin(), a.cos()], dim=1)

    return torch.cat([enc(rows), enc(cols)], dim=1).float()


def resize_table(pe: Tensor, grid: int, g: int) -> Tensor:
    """grid × grid の位置埋め込み (grid², D) を g × g に双三次補間する (1, g², D)．"""
    if g == grid:
        return pe.unsqueeze(0)
    x = pe.reshape(1, grid, grid, -1).permute(0, 3, 1, 2)
    x = F.interpolate(x, size=(g, g), mode="bicubic", align_corners=False)
    return x.permute(0, 2, 3, 1).reshape(1, g * g, -1)
