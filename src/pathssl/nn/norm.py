"""正規化の層．"""

from __future__ import annotations

from torch import nn

LN_EPS = 1e-6
RMS_EPS = 1e-5  # RMSNorm（CAPI の公開コードと同じ）
NORM_KINDS = ("layernorm", "rmsnorm")


def make_norm(dim: int, kind: str = "layernorm", affine: bool = True) -> nn.Module:
    """正規化の層．``layernorm`` は LayerNorm（ε 1e-6），``rmsnorm`` は RMSNorm（ε 1e-5）．affine が偽なら重みを持たない．"""
    if kind == "rmsnorm":
        return nn.RMSNorm(dim, eps=RMS_EPS, elementwise_affine=affine)
    if kind == "layernorm":
        return nn.LayerNorm(dim, eps=LN_EPS, elementwise_affine=affine)
    raise ValueError(f"正規化の種類は {NORM_KINDS} のどれか: {kind!r}")
