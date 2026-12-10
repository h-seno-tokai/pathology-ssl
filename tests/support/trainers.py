"""学習器を合成のデータで作る共通の部品．

``load_cfg`` は ``tests/fixtures/train/`` の設定を読む（ローカルの設定は試験では読まない．``tests/conftest.py``），``make_trainer`` は ``ssl.method`` に合う学習器を作り，グループの表を 1 つずつにする
（データの読み出しを作らずに ``train_step`` を回せるようにする），``synthetic`` は学習器の合成のバッチ，
``capture_records`` は 1 回の更新の記録（``rec.add`` と ``rec.add_table``）を辞書に集める．
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
TRAIN_CONFIGS = REPO / "tests" / "fixtures" / "train"  # 試験の入力の学習の設定


def load_cfg(*files: str, overrides: Iterable[str] = ()) -> dict:
    """``tests/fixtures/train`` の ``files[0]``（型の既定値に重ねる設定）に，残りの ``files``（差分）と ``overrides`` を重ねた設定．"""
    from pathssl.train.config import load_train_config

    return load_train_config([TRAIN_CONFIGS / f for f in files[1:]], base=TRAIN_CONFIGS / files[0],
                             overrides=list(overrides))


def trainer_class(cfg: dict):
    """設定の ``ssl.method`` に合う学習器のクラス（``pathssl-train`` と同じ選び方）．"""
    from pathssl.train.__main__ import _trainer_class

    return _trainer_class(cfg)


def make_trainer(cfg: dict, tmp_path: Path, device: torch.device | str = "cpu", run_dir: Path | None = None):
    """学習器を作り，グループの表（プロジェクト，臓器，施設，倍率）を 1 つずつにする．出力は ``tmp_path`` の下の新しい場所．"""
    device = torch.device(device)
    if run_dir is None:
        run_dir = Path(tempfile.mkdtemp(dir=tmp_path))
    tr = trainer_class(cfg)(cfg, run_dir, device)
    tr._lookups = {k: torch.zeros(1, dtype=torch.long, device=device) for k in ("project", "organ", "institution")}
    groups = {"project": 1, "organ": 1, "institution": 1, "mag": 4}
    setattr(tr, "n_groups" if hasattr(tr, "n_groups") else "_n_groups", groups)
    return tr


def synthetic(tr, n: int, seed: int = 0) -> dict:
    """学習器の合成のバッチ（``n`` 枚．画像と隠し方は ``seed`` から決まる）．"""
    b = tr.synthetic_batch(n, torch.Generator().manual_seed(seed), np.random.default_rng(seed))
    b["worker"], b["state"] = 0, {}
    return b


def capture_records(tr) -> tuple[dict, dict]:
    """学習器の記録（スカラーと表）を辞書に集めるようにする．返す 2 つの辞書に，次の ``train_step`` の記録が入る．"""
    scalars: dict = {}
    tables: dict = {}

    def add(k, v):
        scalars.setdefault(k, []).append(torch.as_tensor(v).detach().float().cpu().clone())

    def add_table(k, v):
        tables.setdefault(k, []).append(torch.as_tensor(v).detach().cpu().clone())

    tr.rec.add = add
    tr.rec.add_table = add_table
    return scalars, tables


def build_trainer(cfg: dict, run_dir: Path, device: torch.device | str = "cpu"):
    """設定に合う学習器（pathssl-train と同じ振り分け）．グループの表は作らない．"""
    return trainer_class(cfg)(cfg, Path(run_dir), torch.device(device))


def patch_jepa(monkeypatch, name: str, value) -> None:
    """JEPA の系統の手法が読む名前（single_view，position_groups など）を，手法のモジュールで差し替える．"""
    import pathssl.methods.capi as C
    import pathssl.methods.ijepa as IJ

    for mod in (C, IJ):
        if hasattr(mod, name):
            monkeypatch.setattr(mod, name, value)


def capi_method_stub(*, seed: int, rank: int, world: int, cfg: dict, spec, teacher_backbone, aug, photo=None):
    """CAPI 型の手法の 1 回の更新（``steps``）の始めの部分を，学習器を作らずに呼ぶための最小の手法．``cfg`` は設定の
    一部（``ca`` の節など）でよい．"""
    import types

    from pathssl.methods.capi import CapiMethod
    from pathssl.methods.regularizers.sac import SACReg

    cfg = {**cfg, "ssl": {**(cfg.get("ssl") or {}), "method": "ca"}}

    moe = types.SimpleNamespace(active=False, teacher_recording=lambda on: None, teacher_routes=lambda: [])
    engine = types.SimpleNamespace(seed=seed, rank=rank, world=world, device=torch.device("cpu"), cfg=cfg, spec=spec,
                                   teacher=types.SimpleNamespace(backbone=teacher_backbone), aug=aug, moe_aux=moe,
                                   step=0)
    m = CapiMethod(engine)
    m.photo = photo
    m.sac = SACReg(0.0, 0, 0.0, "image", 16, [])
    m.gram = types.SimpleNamespace(anchor=None)
    return m


def algo_of(tr):
    """手法の状態を持つもの（学習のエンジンの手法 ``tr.algo``）．"""
    return getattr(tr, "algo", tr)


def method_name_of(tr) -> str | None:
    """学習のエンジンの手法の名前（ca，dino など）．手法を持たなければ None．"""
    algo = getattr(tr, "algo", None)
    return None if algo is None else algo.name
