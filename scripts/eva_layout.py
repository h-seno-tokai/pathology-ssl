#!/usr/bin/env python
"""Camelyon16 と PANDA の配布のファイルを，eva 0.4.2 の ``Camelyon16``・``PANDASmall`` が読む形に並べる（シンボリックリンク）．

    python scripts/eva_layout.py camelyon16 --src <配布の CAMELYON16/> --dst data/camelyon16
    python scripts/eva_layout.py panda --src <展開した prostate-cancer-grade-assessment/> --dst data/panda/prostate-cancer-grade-assessment

- camelyon16: ``<src>/images/{normal,tumor,test}_*.tif`` を ``<dst>/training/normal/``，``training/tumor/``，``testing/images/`` に，
  ``<src>/evaluation/reference.csv``（見出しあり．列 ``image``，``type``）から ``<dst>/testing/reference.csv``（見出しなし．
  拡張子のない ID と ``normal`` か ``tumor``）を作る．
- panda: ``<src>/train.csv`` と ``<src>/train_images/*.tiff`` を ``<dst>`` に並べる．
- ``--copy`` ならリンクでなく写す．元のファイルは変えない．
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

C16 = {"normal_": "training/normal", "tumor_": "training/tumor", "test_": "testing/images"}


def _place(src: Path, dst: Path, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    if copy:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src.resolve())


def camelyon16(src: Path, dst: Path, copy: bool) -> dict[str, int]:
    n = dict.fromkeys(C16.values(), 0)
    for f in sorted((src / "images").glob("*.tif")):
        sub = next((v for k, v in C16.items() if f.name.startswith(k)), None)
        if sub is not None:
            _place(f, dst / sub / f.name, copy)
            n[sub] += 1
    rows = []
    with open(src / "evaluation" / "reference.csv", newline="") as fi:
        for r in csv.DictReader(fi):
            if r["image"].startswith("test_"):
                rows.append([Path(r["image"]).stem, r["type"].strip().lower()])
    (dst / "testing").mkdir(parents=True, exist_ok=True)
    with open(dst / "testing" / "reference.csv", "w", newline="") as fo:
        csv.writer(fo).writerows(rows)
    return {**n, "testing/reference.csv": len(rows)}


def panda(src: Path, dst: Path, copy: bool) -> dict[str, int]:
    _place(src / "train.csv", dst / "train.csv", copy)
    files = sorted((src / "train_images").glob("*.tiff"))
    for f in files:
        _place(f, dst / "train_images" / f.name, copy)
    return {"train_images": len(files)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", choices=("camelyon16", "panda"))
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--copy", action="store_true", help="リンクでなく写す")
    a = ap.parse_args(argv)
    n = (camelyon16 if a.dataset == "camelyon16" else panda)(a.src, a.dst, a.copy)
    print("，".join(f"{k} {v}" for k, v in n.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
