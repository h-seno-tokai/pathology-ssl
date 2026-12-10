"""CAPI 型の predictor の足す型の位置（学習する絶対位置の backbone，``model.pos: learned`` と組で使う）．

部品の共通の形は ``pathssl.ssl.predictor.CrossPos``．回す型（``rope2d``）は ``pathssl.ssl.predictor.RopeCrossPos``．

- ``sincos``: query に固定の 2 次元 sin-cos の位置埋め込みを足す．見えるパッチの番号 mem_idx を渡すと，encoder の出力にも
  同じ形の位置埋め込み（enc_dim 次元）を足す（``SincosCrossPos``）．
- ``encoder``: query に encoder の学習する位置埋め込みのパッチの部分 E（この画像の forward で backbone が足した表）を足す．
  ``pos_mem`` なら，見えるパッチの encoder の出力にも E[mem_idx] を足す（``EncoderCrossPos``）．E の勾配を止めるかは
  ``pred_pos_grad``（学習の側が ``forward_kwargs`` に渡す）．
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from pathssl.nn.pos.sincos import resize_table, sincos_2d

ADDITIVE_KINDS = ("sincos", "encoder")


def _no_coords(kind: str, q_coords, k_coords) -> None:
    if q_coords is not None or k_coords is not None:
        raise ValueError(f"q_coords と k_coords は pred_pos が rope2d のときだけ与える（{kind}）")


def _square(n: int) -> int:
    g = math.isqrt(n)
    if g * g != n:
        raise ValueError(f"pool は正方の格子のパッチだけを扱う: {n} 個")
    return g


class SincosCrossPos(nn.Module):
    """``pred_pos: sincos``: query に固定の 2 次元 sin-cos（dim 次元．``pos_embed``）を足し，mem_idx を渡せば memory にも
    同じ形の表（enc_dim 次元．``mem_pos_embed``）を足す．表は保存しない buffer．"""

    kind = "sincos"
    additive = True
    pos_mem = False

    def __init__(self, dim: int, enc_dim: int, grid: int):
        super().__init__()
        self.grid = grid
        self.register_buffer("pos_embed", sincos_2d(dim, grid), persistent=False)
        self.register_buffer("mem_pos_embed", sincos_2d(enc_dim, grid), persistent=False)

    def cross_inputs(self, mask_token: Tensor, mem: Tensor, tgt_idx: Tensor, prefix: Tensor | None, mem_idx=None,
                     pos=None, q_coords=None, k_coords=None):
        shape = tgt_idx.shape
        _no_coords(self.kind, q_coords, k_coords)
        if pos is not None:
            raise ValueError("pred_pos が sincos のときは pos を与えない")
        if mem_idx is not None:
            mem = mem + self.mem_pos_embed[mem_idx]
        qpos = self.pos_embed[tgt_idx.reshape(shape[0], -1)]
        if prefix is not None:
            mem = torch.cat([prefix.to(mem.dtype), mem], dim=1)
        return mask_token + qpos, mem, None, None

    def pool_inputs(self, mask_token: Tensor, prefix: Tensor, patch: Tensor, pos=None, q_coords=None, k_coords=None):
        b, n, _ = patch.shape
        dt = patch.dtype
        _no_coords(self.kind, q_coords, k_coords)
        g = _square(n)
        if pos is not None:
            raise ValueError("pred_pos が sincos のときは pos を与えない")
        mem = torch.cat([prefix.to(dt), patch + resize_table(self.mem_pos_embed, self.grid, g).to(dt)], dim=1)
        q = (mask_token + resize_table(self.pos_embed, self.grid, g)).to(dt).expand(b, -1, -1)
        return q, mem, None, None

    def forward_kwargs(self, backbone, x: Tensor, keep: Tensor, query: Tensor, o: dict, grad: bool | None) -> dict:
        return {"mem_idx": keep}

    def pool_kwargs(self, backbone, x: Tensor, coords: Tensor | None, device) -> dict:
        return {}


class EncoderCrossPos(nn.Module):
    """``pred_pos: encoder``: query に encoder の学習する位置埋め込みのパッチの部分 E（``pos``）を足す．``pos_mem`` なら
    memory にも E[mem_idx] を足す．重みも buffer も持たない．"""

    kind = "encoder"
    additive = True

    def __init__(self, pos_mem: bool = False):
        super().__init__()
        self.pos_mem = bool(pos_mem)

    def cross_inputs(self, mask_token: Tensor, mem: Tensor, tgt_idx: Tensor, prefix: Tensor | None, mem_idx=None,
                     pos=None, q_coords=None, k_coords=None):
        shape = tgt_idx.shape
        _no_coords(self.kind, q_coords, k_coords)
        if pos is None:
            raise ValueError("pred_pos が encoder のときは pos（encoder の位置埋め込み）を与える")
        table = pos.reshape(-1, pos.shape[-1])
        if self.pos_mem:
            if mem_idx is None:
                raise ValueError("pos_mem のときは mem_idx（見えるパッチの位置）を与える")
            mem = mem + table[mem_idx]
        elif mem_idx is not None:
            raise ValueError("pos_mem でない encoder の predictor には mem_idx を与えない（memory に位置を足さない）")
        qpos = table[tgt_idx.reshape(shape[0], -1)]
        if prefix is not None:
            mem = torch.cat([prefix.to(mem.dtype), mem], dim=1)
        return mask_token + qpos, mem, None, None

    def pool_inputs(self, mask_token: Tensor, prefix: Tensor, patch: Tensor, pos=None, q_coords=None, k_coords=None):
        b, n, _ = patch.shape
        dt = patch.dtype
        _no_coords(self.kind, q_coords, k_coords)
        _square(n)
        if pos is None:
            raise ValueError("pred_pos が encoder のときは pos（encoder の位置埋め込み）を与える")
        pe = pos.reshape(1, -1, pos.shape[-1])
        if pe.shape[1] != n:
            raise ValueError(f"pos の位置の数 {pe.shape[1]} がパッチの数 {n} と違う")
        mem = torch.cat([prefix.to(dt), patch + pe.to(dt) if self.pos_mem else patch], dim=1)
        q = (mask_token + pe).to(dt).expand(b, -1, -1)
        return q, mem, None, None

    def forward_kwargs(self, backbone, x: Tensor, keep: Tensor, query: Tensor, o: dict, grad: bool | None) -> dict:
        """backbone がこの画像の forward で足した位置埋め込みのパッチの部分．grad が偽なら切り離して渡し，predictor が足す位置
        （query と，pos_mem なら memory）を通って ``pos_embed`` に来る勾配を止める（encoder の出力を通る勾配は残る）．"""
        pos = backbone.patch_pos_embed(x)
        kw = {"pos": pos if grad else pos.detach()}
        if self.pos_mem:
            kw["mem_idx"] = keep
        return kw

    def pool_kwargs(self, backbone, x: Tensor, coords: Tensor | None, device) -> dict:
        return {"pos": backbone.patch_pos_embed(x)}


def cross_pos(kind: str, dim: int, enc_dim: int, grid: int, pos_mem: bool = False) -> nn.Module:
    """足す型の predictor の位置の部品（kind は ``sincos`` か ``encoder``．rope2d は backbone の RoPE の部品から作る）．"""
    if kind not in ADDITIVE_KINDS:
        raise ValueError(f"足す型の predictor の位置は {ADDITIVE_KINDS} のどれか: {kind!r}")
    if pos_mem and kind != "encoder":
        raise ValueError("pos_mem は pred_pos が encoder のときだけ（sincos は memory に常に sin-cos を足し，rope2d は位置を足さない）")
    if kind == "sincos":
        return SincosCrossPos(dim, enc_dim, grid)
    return EncoderCrossPos(pos_mem)
