"""隠した位置の中から予測する位置の選び方（名前で登録）．

- 予測する数（``N_PRED``）: ``ceil`` は隠した数 × 割合の切り上げ（1 以上，隠した数以下．設定の型の既定），``int`` は
  CAPI の公開コードの式（切り捨て）．
- 選び方（``SELECTORS``）: ``first`` は隠した番号の列（逆ブロックの生成器が無作為な順に並べたもの）の先頭から n 個．
"""

from __future__ import annotations

import math
from collections.abc import Callable

from torch import Tensor

N_PRED: dict[str, Callable[[int, float], int]] = {}
SELECTORS: dict[str, Callable[..., Tensor]] = {}


def register_n_pred(name: str):
    def deco(fn):
        if name in N_PRED:
            raise ValueError(f"予測する数の式 {name!r} はもう登録してある")
        N_PRED[name] = fn
        return fn
    return deco


def register_selector(name: str):
    def deco(fn):
        if name in SELECTORS:
            raise ValueError(f"予測する位置の選び方 {name!r} はもう登録してある")
        SELECTORS[name] = fn
        return fn
    return deco


def n_pred(rule: str, n_hidden: int, ratio: float) -> int:
    """1 画像で予測する位置の数（``rule`` の式）．"""
    if rule not in N_PRED:
        raise ValueError(f"予測する数の式が不明: {rule!r}（{sorted(N_PRED)}）")
    return N_PRED[rule](n_hidden, ratio)


def select_queries(name: str, hid: Tensor, n: int, **kw) -> Tensor:
    """隠した番号 hid (B, Nm) から予測する位置 (B, n) を選ぶ（``name`` の選び方．kw は選び方が要る値）．"""
    if name not in SELECTORS:
        raise ValueError(f"予測する位置の選び方が不明: {name!r}（{sorted(SELECTORS)}）")
    return SELECTORS[name](hid, n, **kw)


@register_n_pred("ceil")
def n_pred_ceil(n_hidden: int, ratio: float) -> int:
    """隠した位置の ratio（切り上げ）．CAPI の 5% で，ViT-L/16 では隠した 127 個から 7 個．"""
    return min(n_hidden, max(1, math.ceil(n_hidden * ratio)))


@register_n_pred("int")
def n_pred_int(n_hidden: int, ratio: float) -> int:
    """CAPI の公開コードの式: int(隠した数 × ratio)（切り捨て）．"""
    return int(n_hidden * ratio)


@register_selector("first")
def select_first(hid: Tensor, n: int) -> Tensor:
    return hid[:, :n]
