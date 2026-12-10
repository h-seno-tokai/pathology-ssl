"""FFN の副層: dense（``dense``）と DeepSeekMoE 型の MoE（``moe``）．ブロックは FFN を作る関数で受け取る．

FFN は forward の文脈を受け取る口を任意で持つ（MoE だけが持つ．dense の FFN は何も受け取らない）:

- ``enter_forward(tokens, mask, n_prefix)`` と ``exit_forward()``: backbone の 1 回の forward の始めと終わり（``forward_scope``）．
- ``tracks_rows`` が真なら ``enter_rows(rows)`` と ``exit_rows(prev)``: stochastic depth で選んだ画像（``pathssl.nn.block``）．
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Iterator

from torch import Tensor, nn

from pathssl.nn.ffn.dense import dense_ffn
from pathssl.nn.ffn.moe import MoEFFN, MoESpec, RouteRecord, count_mask, load_balance_loss, moe_layers, set_route_recording


@contextlib.contextmanager
def forward_scope(ffns: Iterable[nn.Module], tokens: Tensor, mask: Tensor | None, n_prefix: int) -> Iterator[None]:
    """backbone の 1 回の forward の間，文脈を受け取る FFN に入力のトークン列 (B, P + N, D) と隠したパッチ mask (B, N) を
    知らせる（終わりに戻す）．"""
    users = [f for f in ffns if hasattr(f, "enter_forward")]
    for f in users:
        f.enter_forward(tokens, mask, n_prefix)
    try:
        yield
    finally:
        for f in users:
            f.exit_forward()


__all__ = ["MoEFFN", "MoESpec", "RouteRecord", "count_mask", "dense_ffn", "forward_scope", "load_balance_loss",
           "moe_layers", "set_route_recording"]
