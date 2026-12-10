"""名前を付けた構成（凍結．チェックポイントに保存したプリセット名と構造を変えない）．"""

from __future__ import annotations

from pathssl.backbone.recurrent import RecurrentSpec
from pathssl.backbone.vit import ViTSpec
from pathssl.nn.ffn.moe import MoESpec

ODD12 = (1, 3, 5, 7, 9, 11)
ODD24 = tuple(range(1, 24, 2))
ODD32 = tuple(range(1, 32, 2))
# 大規模事前学習の ViT-L/16 と ViT-H/14．エキスパートと共有エキスパートの幅は，M12 と同じく FFN の中間の次元の 4 分の 1
_L16 = dict(width=1024, depth=24, heads=16, moe=MoESpec(expert_hidden=1024, shared_hidden=1024))
_H14 = dict(width=1280, depth=32, heads=16, patch=14, moe=MoESpec(expert_hidden=1280, shared_hidden=1280))

# コードネーム -> 構成．乱数だけを変えた D12-seed2・M12-seed2 は，学習の設定（seed）で区別する
PRESETS: dict[str, ViTSpec] = {
    "D12": ViTSpec(),
    "M12": ViTSpec(moe_blocks=ODD12),
    "R18": ViTSpec(recurrent=RecurrentSpec()),
    "D18": ViTSpec(depth=18),
    "B12": ViTSpec(width=768, heads=12, moe=MoESpec(expert_hidden=768, shared_hidden=768)),
    "MR18": ViTSpec(moe_blocks=ODD12, recurrent=RecurrentSpec()),
    "M12-all": ViTSpec(moe_blocks=tuple(range(1, 12))),
    "DL": ViTSpec(**_L16),
    "ML": ViTSpec(**_L16, moe_blocks=ODD24),
    "DH": ViTSpec(**_H14),
    "MH": ViTSpec(**_H14, moe_blocks=ODD32),
}
