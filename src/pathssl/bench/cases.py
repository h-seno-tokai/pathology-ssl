"""症例の表: マスクの記録の読み込み，スキャンの組，クラスをそろえる選び方，5 つの分割．

- マスクの記録（JSON．スライド 1 枚に 1 つ）: レベル 0 の大きさと MPP（``slide_props``），組織とアーティファクトのマスクの
  ファイル・MPP・大きさ（``artifact_10x``）．マスクの値は ``pathssl.data.masks.geometry`` と同じ（1 がアーティファクトのない組織）．
- スキャンの組: 記録された 1 ピクセルの大きさ（``openslide.mpp-x`` の文字列）とスキャンの年月の組．
- 選び方: 候補が足りる症例のうち，最も少ないクラスの症例数 n に合わせ，各クラスで ``sha256("case-v1"|症例 ID)`` の昇順に n 症例．
- 分割: 症例 ID の昇順に並べ，クラスを層として ``StratifiedKFold(5, shuffle=True, random_state=0)`` の k 回目のテスト用の集合を
  分割 k（1〜5）とする．分割 k をテスト用，k+1（5 の次は 1）を検証用，残りを学習用とする．
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pathssl.data.core.hashing import sha256_hex

N_FOLDS = 5


@dataclass(frozen=True)
class SlideRecord:
    mpp0: float
    w0: int
    h0: int
    mpp_x: str
    scan_date: str
    mask_file: Path
    mask_mpp: float
    mask_size: tuple[int, int]


def read_record(path: Path) -> SlideRecord:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    p, a = d["slide_props"], d["artifact_10x"]
    mask = Path(a["mask"])
    if not mask.is_absolute():
        mask = Path(path).parent.parent / mask
    return SlideRecord(float(p["mpp0"]), int(p["W0"]), int(p["H0"]), str(p.get("openslide.mpp-x", p["mpp0"])),
                       str(p.get("aperio.Date") or ""), mask, float(a["mpp"]), (int(a["size"][0]), int(a["size"][1])))


def scan_group(mpp_x: str, date: str) -> str:
    """``"0.26253500000000002"`` と ``"03/01/2022"``（月/日/年）から ``"0.262535|2022-03"``．"""
    try:
        mpp = f"{float(mpp_x):g}"
    except ValueError:
        mpp = mpp_x
    parts = date.split("/")
    ym = f"{parts[2]}-{int(parts[0]):02d}" if len(parts) == 3 else "unknown"
    return f"{mpp}|{ym}"


def read_labels(path: Path) -> pd.Series:
    """``case_id,label`` の表．"""
    t = pd.read_csv(path, dtype=str)
    t.columns = ["case_id", "label", *t.columns[2:]]
    return t.set_index("case_id")["label"]


def read_ids(path: Path | None) -> set[str]:
    if path is None or not Path(path).is_file():
        return set()
    t = pd.read_csv(path, dtype=str)
    return set(t.iloc[:, 0])


def balanced_selection(ids: list[str], labels: list[str], eligible: np.ndarray, salt: str = "case-v1") -> np.ndarray:
    """候補が足りる症例（``eligible``）から，各クラス同じ数を選ぶ．選んだかの真偽を返す．"""
    ids = np.asarray(ids)
    labels = np.asarray(labels)
    chosen = np.zeros(len(ids), dtype=bool)
    classes = np.unique(labels[eligible])
    if len(classes) == 0:
        return chosen
    n = min(int((labels[eligible] == c).sum()) for c in classes)
    for c in classes:
        rows = np.flatnonzero(eligible & (labels == c))
        rows = sorted(rows, key=lambda i: (sha256_hex(salt, str(ids[i])), str(ids[i])))
        chosen[rows[:n]] = True
    return chosen


def assign_folds(ids: list[str], labels: list[str], n_folds: int = N_FOLDS, seed: int = 0) -> np.ndarray:
    """症例ごとの分割の番号（1〜n_folds）．入力の順によらない（症例 ID の昇順に並べてから分ける）．"""
    from sklearn.model_selection import StratifiedKFold

    ids = np.asarray(ids)
    order = np.argsort(ids, kind="stable")
    y = np.asarray(labels)[order]
    fold = np.zeros(len(ids), dtype=np.int64)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(skf.split(np.zeros(len(y)), y), start=1):
        fold[order[test]] = k
    return fold


def fold_roles(fold: np.ndarray, k: int, n_folds: int = N_FOLDS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """分割 k を使う回の (学習用，検証用，テスト用) の真偽．分割の番号が 0 の症例はどれにも入らない．"""
    val = k % n_folds + 1
    test_m = fold == k
    val_m = fold == val
    train_m = (fold > 0) & ~test_m & ~val_m
    return train_m, val_m, test_m
