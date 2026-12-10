"""重みの初期化．どちらも ``module.modules()`` の順に乱数を引く（作った順が変わると値が変わる）．"""

from __future__ import annotations

from torch import nn


def trunc_normal_init(module: nn.Module) -> None:
    """線形層の重みを標準偏差 0.02 の切断正規分布，bias を 0，LayerNorm の重みを 1，bias を 0 にする（DINOv2 と I-JEPA の形）．"""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


def xavier_init(module: nn.Module) -> None:
    """CAPI の公開コードの初期化: 線形層の重みを xavier_uniform，bias を 0，正規化の層の重みを 1．
    融合した射影（attention の qkv，cross-attention の kv．属性 ``fused`` に射影の数）は射影ごとに分けて初期化する
    （CAPI は射影ごとに別の線形層）．"""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            parts = getattr(m, "fused", 1)
            for w in m.weight.data.chunk(parts, dim=0):
                nn.init.xavier_uniform_(w)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.LayerNorm, nn.RMSNorm)) and m.weight is not None:
            nn.init.ones_(m.weight)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)


def xavier_init_extra(module: nn.Module) -> None:
    """線形層でない重みを持つ部品の xavier の初期化（``xavier_init_`` を持つ部品を ``modules()`` の順に呼ぶ．
    例: MoE のエキスパートの重みを 1 個ごとに）．"""
    for m in module.modules():
        fn = getattr(m, "xavier_init_", None)
        if fn is not None:
            fn()
