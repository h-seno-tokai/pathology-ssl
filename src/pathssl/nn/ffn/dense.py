"""dense の FFN（2 層の全結合）．"""

from __future__ import annotations

from pathssl.nn.mlp import MLP


def dense_ffn(dim: int, hidden: int, bias: bool = True) -> MLP:
    return MLP(dim, hidden, bias=bias)
