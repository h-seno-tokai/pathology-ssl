"""合成のシャードの置き場（スライドの表，倍率ごとのシャードと索引，予約の表）を作る部品（学習のデータの読み出しの試験）．"""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pandas as pd
from PIL import Image

SLIDES = [("s0", "P0", "TCGA-BRCA", "Inst A"), ("s1", "P1", "TCGA-KIRC", "Inst A"),
          ("s2", "P2", "TCGA-BRCA", "Inst B"), ("s3", "P3", "TCGA-KIRC", "Bank C")]


def _jpeg(value: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (value, 255 - value, 7)).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def make_dataset(root: Path) -> dict[str, bytes]:
    """root の下に合成の置き場を作り，タイルの名前 → JPEG のバイト列を返す（倍率ごとに 2 シャード × 12 枚）．"""
    from pathssl.train.data import MAGCODES

    pd.DataFrame({
        "slide_id": [s[0] for s in SLIDES], "patient_id": [s[1] for s in SLIDES], "project": [s[2] for s in SLIDES],
        "institution": [s[3] for s in SLIDES], "primary_site": ["Breast", "Kidney", "Breast", "Kidney"],
        "scanscope_id": ["X", None, "Y", "X"], "scan_date": ["01/02/10", "03/04/11", None, "05/06/12"],
        "split": ["pretrain"] * 4, **{f"n_written_{m}": [1] * 4 for m in MAGCODES},
    }).to_parquet(root / "slides.parquet")
    (root / "analysis").mkdir()
    pd.DataFrame({"institution_raw": ["Inst A", "Inst B", "Bank C"], "institution": ["A", "B", "C"],
                  "broker_bank_or_group": [False, False, True]}).to_csv(root / "analysis" / "institution_map_v1.csv",
                                                                         index=False)
    payload = {}
    for m in MAGCODES:
        rows = []
        (root / "shards" / "pretrain" / m).mkdir(parents=True)
        (root / "tiles" / "pretrain" / m).mkdir(parents=True)
        for k in range(2):
            name = f"pretrain-{m}-b000-{k:04d}.tar"
            with tarfile.open(root / "shards" / "pretrain" / m / name, "w", format=tarfile.USTAR_FORMAT) as tf:
                for j in range(12):
                    sid = SLIDES[(j + k) % 4][0]
                    key = f"{sid}_{m}_{k}_{j}"
                    data = _jpeg((j * 20 + k * 3) % 256)
                    info = tarfile.TarInfo(f"{key}.jpg")
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
                    rows.append({"key": key, "shard": name, "slide_id": sid, "jpeg_bytes": len(data)})
                    payload[key] = data
        pd.DataFrame(rows).to_parquet(root / "tiles" / "pretrain" / m / "b000.parquet")
    pd.DataFrame({"patient_id": ["P0"], "institution": ["A"], "project": ["BRCA"], "n_slides": [1],
                  "slide_ids": ["s0"]}).to_csv(root / "reserved.csv", index=False)
    return payload
