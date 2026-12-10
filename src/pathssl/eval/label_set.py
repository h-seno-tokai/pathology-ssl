"""症例のラベルの軽い評価（``pathssl.eval.label_probe.LabelProbe``）に使う固定したタイルの集合を作る部品．

軽い評価と本番の評価（``pathssl-bench cls`` の ABMIL．``pathssl.bench.images.read_tile``）は同じ前処理を使う．倍率（``mag``）:

- ``20x``（既定）: 最高解像度（40x）の 448 × 448 を読み，白に重ねて RGB にし，PIL の LANCZOS で 224 × 224 に縮める
  （本番の ``tiles20`` と同じ関数）．
- ``40x``: 最高解像度の 224 × 224 をそのまま読む（縮めない．40x で学習したモデルの評価に選ぶ）．

症例は課題ごとに，その課題のラベルの種類ごとに同じ数までを種から決まる順に選ぶ（``select_cases``，``plan_label_set``．層別）．
出力は ``LabelProbe`` が読む形（images (N,3,224,224) uint8，group，group_names，tasks，meta（mag と前処理））．
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

MAGS = ("20x", "40x")
TILE = 224  # 入力の大きさ


def read_label_tile(slide, x: int, y: int, mag: str) -> Image.Image:
    """最高解像度の (x, y) を左上にしたタイル（224 × 224 の RGB）．``mag`` は 20x（448 を LANCZOS で縮める）か 40x．"""
    from pathssl.bench.images import read_tile
    from pathssl.data.tiles.slide import to_rgb_on_white

    if mag == "20x":
        return read_tile(slide, x, y)
    if mag == "40x":
        return to_rgb_on_white(slide.read_region((int(x), int(y)), 0, (TILE, TILE)))
    raise ValueError(f"mag は {' か '.join(MAGS)}: {mag!r}")


def select_cases(labels: pd.DataFrame, per_class: int, seed: int = 0, eligible: Sequence[str] | None = None) -> list[str]:
    """ラベルの種類ごとに最大 ``per_class`` 症例を，症例 ID と種から決まる順に選ぶ（層別）．``labels`` は列 case と label．
    ``eligible`` を与えたら，その症例だけから選ぶ．返す順は種類の名前の順，その中は選んだ順．"""
    t = labels[["case", "label"]].drop_duplicates("case")
    if eligible is not None:
        t = t[t.case.isin(set(eligible))]
    out = []
    for lab in sorted(t.label.astype(str).unique()):
        ids = t.case[t.label.astype(str) == lab].astype(str).tolist()
        key = {c: hashlib.sha256(f"{seed}|{lab}|{c}".encode()).hexdigest() for c in ids}
        out += sorted(ids, key=lambda c: key[c])[:per_class]
    return out


def plan_label_set(tasks: Mapping[str, pd.DataFrame], per_class: int | Mapping[str, int], seed: int = 0,
                   eligible: Sequence[str] | None = None) -> tuple[list[str], dict[str, dict[str, str]]]:
    """課題ごとに，その課題のラベルの表（列 case，label）から層別に症例を選び（``select_cases``），選んだ症例の和集合と，
    課題ごとの選んだ症例のラベルを返す．どの課題の症例も，その課題のラベルの種類で層別に選ぶ（ほかの課題で選んだ症例に
    たまたま付いたラベルを使わない）．症例の順は課題の順に初めて選ばれた順．"""
    cases: list[str] = []
    labels: dict[str, dict[str, str]] = {}
    for name, t in tasks.items():
        n = per_class if isinstance(per_class, int) else int(per_class[name])
        chosen = select_cases(t, n, seed, eligible)
        lab = dict(zip(t.case.astype(str), t.label.astype(str)))
        labels[name] = {c: lab[c] for c in chosen}
        cases += [c for c in chosen if c not in set(cases)]
    return cases, labels


def build_label_set(cases: Sequence[Mapping[str, Any]], tasks: Mapping[str, tuple[Mapping[str, str], Sequence[str]]],
                    mag: str = "20x", open_slide: Callable[[str], Any] | None = None) -> dict:
    """``cases`` の各項目（case: 症例 ID，slide: スライドの場所，xy: タイルの左上の位置（最高解像度）の列）のタイルを読み，
    ``LabelProbe`` の形にする．``tasks`` は課題の名前 → (症例 ID → ラベル，種類の並び)．ラベルの無い症例は -1．"""
    if mag not in MAGS:
        raise ValueError(f"mag は {' か '.join(MAGS)}: {mag!r}")
    if open_slide is None:
        import openslide

        open_slide = openslide.OpenSlide
    images, group, names = [], [], []
    for gi, c in enumerate(cases):
        slide = open_slide(str(c["slide"]))
        try:
            for x, y in c["xy"]:
                img = read_label_tile(slide, int(x), int(y), mag)
                images.append(torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1))
                group.append(gi)
        finally:
            close = getattr(slide, "close", None)
            if close is not None:
                close()
        names.append(str(c["case"]))
    group_t = torch.tensor(group, dtype=torch.long)
    out_tasks = {}
    for name, (lab, classes) in tasks.items():
        pos = {k: i for i, k in enumerate(classes)}
        per_case = torch.tensor([pos.get(lab.get(n), -1) if n in lab else -1 for n in names], dtype=torch.long)
        out_tasks[name] = {"labels": per_case[group_t], "classes": list(classes)}
    return {"images": torch.stack(images), "group": group_t, "group_names": names, "tasks": out_tasks,
            "meta": {"mag": mag, "tile": TILE,
                     "preprocess": "448 → LANCZOS 224（pathssl.bench.images.read_tile）" if mag == "20x" else "224（縮めない）"}}


def file_mag(d: Mapping[str, Any]) -> str:
    """集合のファイルの倍率（meta.mag．無いファイルは，40x の 224 をそのまま保存していた前の作り方）．"""
    return str((d.get("meta") or {}).get("mag", "40x"))
