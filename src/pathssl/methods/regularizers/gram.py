"""Gram anchoring（DINOv3，arXiv:2508.10104 の 4 節）: 固定した錨の teacher の隠さない同じ画像のパッチと，student の見せた
パッチの Gram の差（``reg.gram.*``）．重みは ``reg.gram.start`` サンプルから ``reg.gram.warmup`` サンプルで 0 から上げる．
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor


def gram_anchor_loss(student: Tensor, anchor: Tensor) -> Tensor:
    """Gram anchoring の損失: 画像ごとに L2 で正規化したパッチ（(B, K, D)）どうしの内積の行列の，student と錨の差の 2 乗の
    平均（(1/(B·K²)) Σ）．錨は勾配を持たない．"""
    xs = F.normalize(student.float(), dim=-1)
    xa = F.normalize(anchor.float(), dim=-1)
    return (xs @ xs.transpose(1, 2) - xa @ xa.transpose(1, 2)).square().mean()


class GramAnchor:
    name = "gram"

    def __init__(self, weight: float, start: int, warmup: int, batch_size: int, anchor_path: Path | None):
        self.weight, self.start, self.warmup, self.batch_size = weight, start, warmup, batch_size
        self.anchor_path = anchor_path
        self.anchor = None

    @classmethod
    def from_config(cls, cfg: dict, method: str) -> GramAnchor:
        r = (cfg.get("reg") or {}).get("gram") or {}
        weight = float(r.get("weight") or 0.0)
        start = int(r.get("start") or 0)
        warmup = int(r.get("warmup") or 0)
        path = None
        if weight:
            if method != "capi":
                raise ValueError(f"reg.gram.weight（Gram anchoring）は CAPI 型だけ（{method}）")
            if not r.get("anchor"):
                raise SystemExit("reg.gram.weight には reg.gram.anchor（錨の teacher_*.pt）が要る")
            path = Path(r["anchor"]).expanduser()
            if not path.is_absolute():  # 相対なら出力の親ディレクトリ（paths.runs）から
                from pathssl.train.config import require_paths

                path = require_paths(cfg, "runs")["runs"] / path
        return cls(weight, start, warmup, int(cfg["optim"]["batch_size"]), path)

    def load_anchor(self, loader, device, width: int, grid: int) -> None:
        """錨の backbone を読む（loader(path, device)．錨の ViT を作る乱数で学習の乱数の流れを変えない）．"""
        with torch.random.fork_rng(devices=[]):
            self.anchor = loader(self.anchor_path, device)
        if (self.anchor.spec.width, self.anchor.spec.grid) != (width, grid):
            raise SystemExit(f"錨の (幅, 格子) {(self.anchor.spec.width, self.anchor.spec.grid)} が学習するモデルと違う")

    def weight_at(self, step: int) -> float:
        """更新 step の重み: gram_start サンプルから gram_warmup サンプルで 0 から gram_weight に上げる．"""
        seen = step * self.batch_size
        if self.warmup <= 0:
            return self.weight if seen >= self.start else 0.0
        return self.weight * min(max((seen - self.start) / self.warmup, 0.0), 1.0)

    def loss(self, student: Tensor, anchor: Tensor) -> Tensor:
        return gram_anchor_loss(student, anchor)
