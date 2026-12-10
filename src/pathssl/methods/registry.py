"""手法の登録の表: 名前 → 手法のクラス．設定の ``ssl.method`` から手法を選ぶ．"""

from __future__ import annotations

METHODS: dict[str, type] = {}


def register_method(name: str):
    def deco(cls):
        if name in METHODS:
            raise ValueError(f"手法 {name!r} はもう登録してある")
        cls.name = name
        METHODS[name] = cls
        return cls
    return deco


def method_name(cfg: dict) -> str | None:
    """設定の手法の名前（``ssl.method``）．"""
    return (cfg.get("ssl") or {}).get("method")


def method_class(cfg: dict) -> type:
    _load()
    name = method_name(cfg)
    if name is None:
        raise SystemExit(f"ssl.method を与える（{', '.join(sorted(METHODS))}）")
    if name not in METHODS:
        raise ValueError(f"学習のエンジンに手法 {name!r} がない（{sorted(METHODS)}）")
    return METHODS[name]


def has_method(cfg: dict) -> bool:
    _load()
    return method_name(cfg) in METHODS


def _load() -> None:
    """登録する手法のモジュールを読む（読むと表に載る）．"""
    import pathssl.methods.capi  # noqa: F401
    import pathssl.methods.dino  # noqa: F401
    import pathssl.methods.ijepa  # noqa: F401
