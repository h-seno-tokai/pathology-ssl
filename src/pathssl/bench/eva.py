"""eva（kaiko.ai の評価の枠組み）に渡す backbone．このモジュールは eva を import しない．

eva の設定の ``eva.core.models.wrappers.ModelFromFunction`` の ``path`` に ``pathssl.bench.eva.build`` を書き，``arguments`` に
``ckpt``，``preset``，``iters``，``readout`` を環境変数から渡す（値は文字列で届くので，ここで型を直す）．``checkpoint_path`` は
使わない．``readout``（``cls`` か ``mean``）を与えると，構成の readout を上書きする．

- 入力: eva が大きさをそろえて標準化した (B, 3, 224, 224) の float32．標準化をし直さない．
- 順伝播は自動混合精度（型は ``pathssl.amp``．bfloat16 を持つ GPU では bfloat16）で行い，CLS (B, D) を float32 にして返す．
- 推論に乱数を含むモデル: 呼ばれた回数 b（0 から数える）を数え，順伝播の前に入力と同じ device の ``torch.Generator`` を
  ``manual_seed(b)`` で作り直す．
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from pathssl.amp import check_finite
from pathssl.eval.encoders import encode
from pathssl.eval.features import load_teacher
from pathssl.backbone import ViT, build_vit, spec_from_dict


def _none(v):
    return None if v is None or str(v).strip().lower() in ("", "null", "none") else v


class EvaBackbone(nn.Module):
    def __init__(self, vit: ViT, iters: int | None = None):
        super().__init__()
        self.vit = vit.eval()
        self.iters = iters
        self.calls = 0
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.train(False)

    def train(self, mode: bool = True):  # 常に推論の状態にしておく
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        gen = None
        if self.vit.spec.recurrent is not None:
            gen = torch.Generator(device=x.device).manual_seed(self.calls)
        self.calls += 1
        out = encode(self.vit, x, iters=self.iters, generator=gen)
        check_finite(out["cls"], "CLS")
        return out["cls"].float()


def build(ckpt: str | None = None, preset: str | None = None, iters: str | int | None = None,
          readout: str | None = None) -> nn.Module:
    """``ckpt`` があれば teacher の backbone，なければ ``preset`` の構成を ``torch.manual_seed(0)`` の後に作ったもの．"""
    ckpt, preset, iters, readout = _none(ckpt), _none(preset), _none(iters), _none(readout)
    model = {"readout": str(readout)} if readout else {}
    if ckpt:
        vit, _ = load_teacher(Path(ckpt), torch.device("cpu"), model=model)
    elif preset:
        torch.manual_seed(0)
        vit = build_vit(spec_from_dict({"preset": str(preset), **model}))
    else:
        raise ValueError("ckpt か preset を与える（PATHSSL_CKPT か PATHSSL_PRESET）")
    return EvaBackbone(vit, int(iters) if iters is not None else None)
