"""評価の設定．``configs/bench/base.yaml`` に，同じ場所の ``base.local.yaml``（パスとクラスの名前など，追跡しない）と
``--config`` で足したファイルを，この順に重ねる（後のものが強い）．読み方は学習の設定と同じ．
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pathssl.train.config import load_layered_config


def load_bench_config(files: Iterable[str | Path], overrides: Iterable[str] = ()) -> dict[str, Any]:
    files = [Path(f) for f in files]
    if not files:
        raise SystemExit("--config を与える（configs/bench/base.yaml など）")
    return load_layered_config(files, base=files[0].with_name("base.yaml"), overrides=overrides)


def need(cfg: dict, *keys: str) -> dict[str, Path]:
    """``paths`` の値をパスで返す．ないものがあれば止める．"""
    paths = cfg.get("paths") or {}
    missing = [k for k in keys if not paths.get(k)]
    if missing:
        raise SystemExit(f"paths に {missing} がない（configs/bench/base.local.yaml か --override paths.<名前>=... で与える）")
    return {k: Path(paths[k]).expanduser() for k in keys}
