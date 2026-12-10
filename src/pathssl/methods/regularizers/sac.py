"""SACReg（λ-JEPA）: student の見えるパッチの出力にかける正則化（``reg.sac.*``）．

標本は ``reg.sac.mode`` で選ぶ（``image`` は画像ごとの平均，``token`` は画像ごとに見せたパッチから無作為に選んだ
``reg.sac.tokens_per_image`` 個のトークン）．射影は更新ごとに引き直す d × ``reg.sac.dim`` の無作為な正規直交の射影
（勾配を蓄積する全回と全 GPU で同じ）．``reg.sac.layers`` の中ほどのブロックにも同じ標本の位置・射影・重みでかける．
損失は ``pathssl.ssl.sacreg_loss``．詳しい流れは ``pathssl.methods.jepa_base`` の docstring．
"""

from __future__ import annotations

import torch
from torch import Tensor

from pathssl.methods.common import _seed
from pathssl.ssl import random_slice, sacreg_loss


class SACReg:
    name = "sac"

    def __init__(self, weight: float, dim: int, eps: float, mode: str, tokens: int, layers: list[int]):
        self.weight, self.dim, self.eps, self.mode, self.tokens, self.layers = weight, dim, eps, mode, tokens, layers

    @classmethod
    def from_config(cls, r: dict, method: str, spec, micro_total: int) -> SACReg:
        """設定の ``reg.sac`` の節から作り，組を確かめる（method は手法の系統，micro_total は 1 回の forward の全 GPU の枚数）．"""
        weight = float(r.get("weight") or 0.0)
        dim = int(r.get("dim") or 0)
        eps = float(r.get("eps") or 0.0)
        mode = str(r.get("mode") or "image")
        tokens = int(r.get("tokens_per_image") or 16)
        if mode not in ("image", "token"):
            raise ValueError(f"reg.sac.mode は image か token: {mode!r}")
        if tokens < 1:
            raise ValueError(f"reg.sac.tokens_per_image は 1 以上: {tokens}")
        if weight:
            if method != "capi":
                raise ValueError(f"reg.sac.weight（SACReg）は CAPI 型だけ（{method}）")
            if not 0 < dim <= spec.width:
                raise ValueError(f"reg.sac.dim は 1 以上 backbone の幅 {spec.width} 以下: {dim}")
            if micro_total < 2:
                raise ValueError("SACReg には，1 回の forward で全 GPU の合計 2 枚以上が要る")
        layers = [int(i) for i in (r.get("layers") or [])]
        if layers:
            if not weight or mode != "token":
                raise ValueError("reg.sac.layers には reg.sac.weight と mode token が要る")
            bad = [i for i in layers if not 0 <= i < spec.depth - 1]
            if bad or len(set(layers)) != len(layers):
                raise ValueError(f"reg.sac.layers は 0 以上 {spec.depth - 1} 未満の重ならない番号: {layers}")
        return cls(weight, dim, eps, mode, tokens, layers)

    def projection(self, width: int, seed: int, step: int, device) -> Tensor | None:
        """更新 step の射影（更新の番号だけから決める．重みが 0 なら None）．"""
        return random_slice(width, self.dim, _seed(seed, step, 9)).to(device) if self.weight else None

    def token_samples(self, tokens: Tensor, seed: int, rank: int, micro_id: int) -> Tensor:
        """sac_mode token の標本: 画像ごとに見せたトークン（(B, K, D)）から無作為に min(t, K) 個を選び，(B·t, D) の float32 に
        する（勾配はつながったまま）．選ぶ乱数は GPU と回ごとの専用の Generator から引き，学習の乱数の流れを変えない．"""
        b, k, d = tokens.shape
        t = min(self.tokens, k)
        g = torch.Generator(device=tokens.device)
        g.manual_seed(_seed(seed, rank, micro_id, 10))
        idx = torch.rand(b, k, generator=g, device=tokens.device).argsort(1)[:, :t]
        return tokens.gather(1, idx[..., None].expand(b, t, d)).reshape(b * t, d).float()

    def loss(self, samples: Tensor, proj: Tensor) -> Tensor:
        return sacreg_loss(samples, proj, self.eps)
