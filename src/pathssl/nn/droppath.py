"""stochastic depth（画像ごとに副層を飛ばす）．"""

from __future__ import annotations

import torch
from torch import Tensor


def drop_residual(x: Tensor, fn, drop: float) -> Tensor:
    """x + fn(x, rows) の stochastic depth（CAPI の公開コードの ``EfficientResidual`` と同じ形）．

    drop > 0 なら，バッチから int(B × (1 − drop)) 枚（1 枚以上）を乱数で選び，その画像だけを fn に通して，B / 選んだ枚数 を
    掛けて足す．fn は (選んだ画像の入力, 選んだ画像の番号) を受ける（選ばなければ番号は None）．
    """
    if drop <= 0:
        return x + fn(x, None)
    b = x.shape[0]
    n_keep = max(int(b * (1 - drop)), 1)
    rows = torch.randperm(b, device=x.device)[:n_keep]
    return torch.index_add(x, 0, rows, fn(x.index_select(0, rows), rows).to(x.dtype), alpha=b / n_keep)
