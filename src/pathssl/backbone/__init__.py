"""backbone（ViT）．名前を付けた構成（``PRESETS``）と，設定の辞書から作る ``build_vit``．"""

from __future__ import annotations

from dataclasses import fields, replace
from typing import Any

from pathssl.backbone.presets import ODD12, ODD24, ODD32, PRESETS
from pathssl.backbone.recurrent import RecurrentSpec, RecurrentViT, initial_state, sample_iterations
from pathssl.backbone.vit import CAPI_LAYOUT, DEFAULT_LAYOUT, LAYOUT_KEYS, ViT, ViTSpec, capi_layout, check_pos
from pathssl.nn.ffn.moe import MoEFFN, MoESpec, RouteRecord, load_balance_loss
from pathssl.nn.pos import POS_KINDS


def spec_from_dict(cfg: dict[str, Any]) -> ViTSpec:
    """設定の ``model`` の節（``{"preset": "M12", "norm": "sandwich", ...}``）から ``ViTSpec`` を作る（preset の値を
    上書きする）．"""
    cfg = dict(cfg)
    base = PRESETS[cfg.pop("preset")] if "preset" in cfg else ViTSpec()
    moe = cfg.pop("moe", None)
    rec = cfg.pop("recurrent", None)
    if moe is not None:
        cfg["moe"] = replace(base.moe, **moe)
    if rec is not None:
        cfg["recurrent"] = replace(base.recurrent or RecurrentSpec(), **rec) if rec else None
    if "moe_blocks" in cfg:
        cfg["moe_blocks"] = tuple(cfg["moe_blocks"])
    known = {f.name for f in fields(ViTSpec)}
    unknown = set(cfg) - known
    if unknown:
        raise ValueError(f"model に不明な項目: {sorted(unknown)}")
    if "pos" in cfg and cfg["pos"] not in POS_KINDS:
        raise ValueError(f"model.pos は {' か '.join(POS_KINDS)}: {cfg['pos']!r}")
    return replace(base, **cfg)


def build_vit(cfg: dict[str, Any] | ViTSpec) -> ViT:
    """構成（``ViTSpec`` か設定の辞書）の backbone．Recurrent Depth なら ``RecurrentViT``．"""
    spec = cfg if isinstance(cfg, ViTSpec) else spec_from_dict(cfg)
    return RecurrentViT(spec) if spec.recurrent is not None else ViT(spec)


__all__ = [
    "CAPI_LAYOUT", "DEFAULT_LAYOUT", "LAYOUT_KEYS", "ODD12", "ODD24", "ODD32", "MoEFFN", "MoESpec", "PRESETS", "RecurrentSpec", "RecurrentViT", "RouteRecord", "ViT",
    "ViTSpec", "build_vit", "capi_layout", "check_pos", "initial_state", "load_balance_loss", "sample_iterations",
    "spec_from_dict",
]
