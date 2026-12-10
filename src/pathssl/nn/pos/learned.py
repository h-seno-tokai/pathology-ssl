"""学習する絶対位置（足す型の位置の部品）．"""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn


class LearnedPos(nn.Module):
    """足す型の位置の部品（学習する絶対位置）．表そのもの（``pos_embed`` (1, n_cls + grid², D)）は backbone が持つ
    （保存する重みのキーを ``pos_embed`` のままにするため）．この部品は重みを持たず，表の使い方だけを決める:
    先頭の ``n_cls`` 個は CLS の分，残りはパッチの分で，格子が学習のときと違えば双三次補間する．"""

    kind = "learned"
    additive = True  # トークンに埋め込みを足す

    def __init__(self, grid: int, n_cls: int):
        super().__init__()
        self.grid = int(grid)
        self.n_cls = int(n_cls)

    def patch_table(self, table: Tensor, h: int, w: int) -> Tensor:
        """h × w の格子のパッチに足す位置埋め込み (1, h·w, D)（学習の格子なら表のパッチの部分そのもの）．"""
        g = self.grid
        pe = table[:, self.n_cls:]
        if (h, w) == (g, g):
            return pe
        pe = pe.reshape(1, g, g, -1).permute(0, 3, 1, 2)
        pe = F.interpolate(pe, size=(h, w), mode="bicubic", align_corners=False)
        return pe.permute(0, 2, 3, 1).reshape(1, h * w, -1)
