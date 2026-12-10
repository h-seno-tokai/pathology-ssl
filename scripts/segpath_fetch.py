#!/usr/bin/env python
"""SegPath（Zenodo）の課題ごとの tar.gz と ``<抗原>_fileinfo.csv`` を取得し，md5 を Zenodo のレコードの値と照合する．

    python scripts/segpath_fetch.py --dir <置き場> [--task panCK_Epithelium ...] [--no-download]

合った tar.gz には印 ``<ファイル>.md5ok``（md5 を 1 行）を置く．``pathssl-patch segpath-cut`` は印のある tar.gz だけを
切り分ける．``--no-download`` なら取得せず，置き場にあるファイルを照合するだけ．取得は途中のファイル（``.part``）から続ける．
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

# 課題（<抗原>_<種類>）→ Zenodo のレコードの番号
RECORDS = {
    "panCK_Epithelium": 7412731, "aSMA_SmoothMuscle": 7412732, "CD235a_RBC": 7412580, "ERG_Endothelium": 7412512,
    "CD45RB_Leukocyte": 7412739, "CD3CD20_Lymphocyte": 7412529, "MNDA_MyeloidCell": 7412690, "MIST1_PlasmaCell": 7412500,
}
API = "https://zenodo.org/api/records/"
CHUNK = 1 << 24


def record_md5(record: int) -> dict[str, str]:
    """レコードのファイルの名前 → md5（Zenodo の API）．"""
    with urllib.request.urlopen(API + str(record), timeout=60) as r:
        d = json.load(r)
    return {f["key"]: f["checksum"].removeprefix("md5:") for f in d["files"]}


def download(url: str, dest: Path) -> None:
    """``dest`` に取得する（``.part`` があれば続きから）．"""
    part = dest.with_name(dest.name + ".part")
    start = part.stat().st_size if part.is_file() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if start and r.status == 206 else "wb") as f:
        while chunk := r.read(CHUNK):
            f.write(chunk)
    part.replace(dest)


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, required=True, help="置き場（configs/patch の paths.segpath_zenodo）")
    ap.add_argument("--task", nargs="+", choices=sorted(RECORDS), help="課題（既定はすべて）")
    ap.add_argument("--no-download", action="store_true", help="取得せず，置き場のファイルを照合するだけ")
    a = ap.parse_args(argv)
    a.dir.mkdir(parents=True, exist_ok=True)
    bad = []
    for task in a.task or list(RECORDS):
        rec = RECORDS[task]
        want = record_md5(rec)
        antigen = task.split("_")[0]
        for name, mark in ((f"{task}.tar.gz", True), (f"{antigen}_fileinfo.csv", False)):
            path = a.dir / name
            marker = a.dir / f"{name}.md5ok"
            if marker.is_file() and path.is_file() and marker.read_text().strip() == want[name]:
                print(f"{name}: 済み", flush=True)
                continue
            if not path.is_file():
                if a.no_download:
                    bad.append(f"{name}: ない")
                    continue
                print(f"{name}: 取得（record {rec}）", flush=True)
                download(f"https://zenodo.org/records/{rec}/files/{name}?download=1", path)
            got = md5_of(path)
            if got != want[name]:
                bad.append(f"{name}: md5 {got} ≠ {want[name]}")
                continue
            if mark:
                marker.write_text(got + "\n")
            print(f"{name}: md5 一致", flush=True)
    for b in bad:
        print(b, file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
