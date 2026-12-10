"""DINO と iBOT のヘッド．3 層の全結合（GELU）の後に長さ 1 に正規化し，重みを正規化した線形層で最終の次元に写す．

最後の層の重みは ``g * v / ||v||``（行ごと）で，``g`` は 1 に固定する（学習しないパラメータとして持つ）．
``L2NormLinear`` は CAPI の student の head（入力を長さ 1 に正規化し，``g`` も学習する重みを正規化した線形層）．
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class WeightNormLinear(nn.Module):
    """重みを ``g * v / ||v||``（行ごと）にした bias のない線形層．``train_g`` が偽なら g は 1 に固定する（DINO と iBOT）．
    真なら g も学習する（CAPI の公開コードの head．g の初期値は 1）．"""

    def __init__(self, in_dim: int, out_dim: int, train_g: bool = False):
        super().__init__()
        self.weight_v = nn.Parameter(torch.empty(out_dim, in_dim))
        self.weight_g = nn.Parameter(torch.ones(out_dim, 1), requires_grad=train_g)
        nn.init.trunc_normal_(self.weight_v, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight_g * F.normalize(self.weight_v, dim=1))


class DINOHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 16384, hidden: int = 2048, bottleneck: int = 384):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, bottleneck),
        )
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        self.last_layer = WeightNormLinear(bottleneck, out_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.last_layer(F.normalize(self.mlp(x), dim=-1))


class L2NormLinear(nn.Module):
    """CAPI の公開コードの student の head: 入力を長さ 1 に正規化してから，bias のない重みを正規化した線形層（既定は g も
    学習する．``train_g`` が偽なら g を 1 に固定し，出力は cos になる）．"""

    def __init__(self, in_dim: int, out_dim: int, train_g: bool = True):
        super().__init__()
        self.last_layer = WeightNormLinear(in_dim, out_dim, train_g=train_g)

    def forward(self, x: Tensor) -> Tensor:
        return self.last_layer(F.normalize(x, dim=-1))
