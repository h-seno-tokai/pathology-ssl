"""Transformer のブロック（自己注意と FFN）．

pre-LN（注意と FFN の前に正規化）で，各副層の出力に LayerScale を掛ける（``use_layerscale`` が偽なら掛けない）．
``norm="sandwich"`` では，さらに残差を足した後にも正規化をかける．FFN は作る関数（``ffn``）で受け取る（dense の MLP か
MoE か，ブロックは区別しない）．

``drop_path`` > 0 なら，勾配を計算する学習の forward で stochastic depth をかける（``pathssl.nn.droppath``）: attention と FFN の
副層ごとに独立に，選んだ画像だけを副層に通す．FFN が ``tracks_rows`` を真にしていれば，選んだ画像の番号を
``enter_rows`` と ``exit_rows`` で FFN に知らせる（MoE の負荷の記録をその画像に限る）．
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn

from pathssl.nn.attention import Attention
from pathssl.nn.droppath import drop_residual
from pathssl.nn.norm import make_norm
from pathssl.nn.pos.rope2d import RopeTables, select_rows

NORM_PLACES = ("pre", "sandwich")


class LayerScale(nn.Module):
    def __init__(self, dim: int, init: float):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), float(init)))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, ffn: Callable[[], nn.Module], layerscale: float, norm: str = "pre",
                 norm_kind: str = "layernorm", bias: bool = True, use_layerscale: bool = True, drop_path: float = 0.0):
        super().__init__()
        if norm not in NORM_PLACES:
            raise ValueError(f"norm は pre か sandwich: {norm!r}")
        self.norm1 = make_norm(dim, norm_kind)
        self.attn = Attention(dim, heads, bias=bias)
        self.ls1 = LayerScale(dim, layerscale) if use_layerscale else nn.Identity()
        self.norm2 = make_norm(dim, norm_kind)
        self.ffn = ffn()
        self.ls2 = LayerScale(dim, layerscale) if use_layerscale else nn.Identity()
        self.sandwich = norm == "sandwich"
        if self.sandwich:
            self.post1 = make_norm(dim, norm_kind)
            self.post2 = make_norm(dim, norm_kind)
        self.drop_path = float(drop_path)
        self.ffn_tracks_rows = bool(getattr(self.ffn, "tracks_rows", False))

    def _ffn(self, x: Tensor, rows: Tensor | None) -> Tensor:
        """FFN の副層．rows（stochastic depth で選んだ画像の番号）があれば，FFN に知らせてから通す．"""
        if rows is None or not self.ffn_tracks_rows:
            return self.ls2(self.ffn(self.norm2(x)))
        prev = self.ffn.enter_rows(rows)
        try:
            return self.ls2(self.ffn(self.norm2(x)))
        finally:
            self.ffn.exit_rows(prev)

    def forward(self, x: Tensor, rope: RopeTables | None = None) -> Tensor:
        """rope は RoPE の (cos, sin)（回す型の位置のときだけ）．"""
        if self.drop_path and self.training and torch.is_grad_enabled():
            if rope is None:
                x = drop_residual(x, lambda h, _: self.ls1(self.attn(self.norm1(h))), self.drop_path)
            else:  # 表は画像ごとに違う（register の座標）ので，選んだ画像の行を取る
                x = drop_residual(x, lambda h, rows: self.ls1(self.attn(self.norm1(h), select_rows(rope, rows))),
                                  self.drop_path)
            if self.sandwich:
                x = self.post1(x)
            x = drop_residual(x, self._ffn, self.drop_path)
            return self.post2(x) if self.sandwich else x
        x = x + self.ls1(self.attn(self.norm1(x), rope))
        if self.sandwich:
            x = self.post1(x)
        x = x + self.ls2(self.ffn(self.norm2(x)))
        if self.sandwich:
            x = self.post2(x)
        return x
