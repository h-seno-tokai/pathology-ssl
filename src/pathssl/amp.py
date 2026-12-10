"""評価（特徴の取り出しと評価のヘッド）の自動混合精度の型．

型は環境変数 ``PATHSSL_AMP_DTYPE``（``auto``，``bf16``，``fp16``，``fp32``．既定は ``auto``）で決める．

- ``auto``: GPU が bfloat16 を持つ（計算能力 8.0 以上）なら bfloat16，持たない（Turing の RTX 8000 など）なら float16．
  ``torch.cuda.is_bf16_supported()`` は既定では模擬の bfloat16 でも真を返す（RTX 8000 で真．遅い）ので使わない．
- ``fp32``: 自動混合精度を使わない（float16 で値が溢れるとき）．
- CPU では，どの値でも自動混合精度を使わない．

学習の順伝播（``pathssl.methods`` の手法）はこの設定を読まない．
"""

from __future__ import annotations

import os

import torch
from torch import Tensor

ENV = "PATHSSL_AMP_DTYPE"
NAMES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def has_bf16(device: torch.device) -> bool:
    """GPU が bfloat16 の演算を持つか（計算能力 8.0 以上）．"""
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8


def amp_dtype(device: torch.device | str) -> torch.dtype:
    """``device`` での自動混合精度の型．float32 は自動混合精度を使わないことを表す．"""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    name = (os.environ.get(ENV) or "auto").strip().lower()
    if name != "auto" and name not in NAMES:
        raise ValueError(f"{ENV} は auto，bf16，fp16，fp32 のどれか: {name!r}")
    if device.type != "cuda":
        return torch.float32
    if name == "auto":
        return torch.bfloat16 if has_bf16(device) else torch.float16
    return NAMES[name]


def autocast(device: torch.device | str) -> torch.autocast:
    """``device`` での自動混合精度（型は ``amp_dtype``．float32 と CPU では切る）．"""
    device = torch.device(device)
    dt = amp_dtype(device)
    return torch.autocast(device.type, dtype=dt if dt != torch.float32 else torch.bfloat16,
                          enabled=dt != torch.float32)


def check_finite(x: Tensor, where: str) -> None:
    """float16 の自動混合精度のときだけ，出力が溢れていないか確かめる（溢れていれば止める．ほかの型では何もしない）．"""
    if amp_dtype(x.device) == torch.float16 and not bool(torch.isfinite(x).all()):
        raise FloatingPointError(f"{where}: 出力に NaN か inf がある．{ENV}=fp32 で計算し直す")
