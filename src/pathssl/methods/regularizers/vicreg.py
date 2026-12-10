"""VICReg の項（``reg.vicreg.var_weight``，``cov_weight``，C-JEPA の ``reg.vicreg.ctx_*_weight``）: I-JEPA の student の CLS からの
予測にかける分散と共分散，I-JEPA の見えるパッチの出力の画像ごとの平均にかける分散・共分散・target encoder の画像全体の平均に
近づける項（``pathssl.ssl.variance_covariance_loss``）．``reg.vicreg.gather`` なら 1 回の forward の全 GPU の標本で計算する．
"""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor

from pathssl.ssl import variance_covariance_loss


class VICReg:
    name = "vicreg"

    def __init__(self, var_weight: float, cov_weight: float, ctx_weights: tuple[float, float, float], gather: bool):
        self.var_weight, self.cov_weight, self.ctx_weights, self.gather = var_weight, cov_weight, ctx_weights, gather

    @classmethod
    def from_config(cls, r: dict, method: str, micro_total) -> VICReg:
        """設定の ``reg.vicreg`` の節から作り，組を確かめる（micro_total(gather) は 1 回の forward の枚数）．"""
        ctx = tuple(float(r.get(k) or 0.0) for k in ("ctx_var_weight", "ctx_cov_weight", "ctx_sim_weight"))
        if any(ctx) and method != "ijepa":
            raise ValueError(f"reg.vicreg.ctx_*_weight（C-JEPA の VICReg）は ijepa だけ（{method}）")
        return cls(float(r["var_weight"]), float(r["cov_weight"]), ctx, bool(r.get("gather", True)))

    def check_batch(self, method: str, micro: int) -> None:
        """分散と共分散は 1 回の forward のバッチ（gather なら全 GPU の分）の統計なので，2 枚以上が要る．"""
        if any(self.ctx_weights[:2]) or self.var_weight or self.cov_weight:
            if method == "ijepa" and micro < 2:
                raise ValueError("分散と共分散の項には，1 回の forward で 2 枚以上が要る")

    def add(self, loss: Tensor, parts: dict, cls_pred: Tensor, ctx: Tensor | None, t_patch: Tensor,
            keep_outputs: bool) -> Tensor:
        """CLS の予測の分散・共分散と，見えるパッチの出力の C-JEPA の項を損失に足す（記録の値は parts に入れる）．"""
        gather = self.gather
        if self.var_weight or self.cov_weight:
            v, c = variance_covariance_loss(cls_pred, gather=gather)
            loss = loss + self.var_weight * v + self.cov_weight * c
            parts["var"], parts["cov"] = v, c
        # C-JEPA の VICReg（ijepa だけ）: student の見えるパッチの出力の画像ごとの平均 z（(B, D)，最後の LayerNorm の後）
        wv, wc, ws = self.ctx_weights
        if wv or wc or ws:
            z = ctx.float()
            if wv or wc:
                v, c = variance_covariance_loss(z, gather=gather)
                loss = loss + wv * v + wc * c
                parts["ctx_var"], parts["ctx_cov"] = v, c
            if ws:
                # target encoder（勾配なし）の画像全体のパッチの出力の平均に近づける（VICReg の invariance と同じ二乗誤差の平均）
                sim = F.mse_loss(z, t_patch.float().mean(1))
                loss = loss + ws * sim
                parts["ctx_sim"] = sim
            if keep_outputs:
                parts["ctx_std"] = z.detach().std(0).mean()  # z の次元ごとのバッチの標準偏差の平均（潰れの見張り）
        return loss
