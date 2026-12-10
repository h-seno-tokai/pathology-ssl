"""領域のパッチトークンの取り出し（数の回帰とルーティングの解析に使う）．

- 入力: ``regions40/<症例 ID>.tar`` の 288×288 の PNG の中央の 224×224．表（``regions40.parquet``）の順（症例 ID，番号の順）に
  ``batch`` 枚ずつのバッチにする（推論に乱数を含むモデルの種はバッチの番号）．
- 出力: タグごとのパッチトークン (領域, N, D)（float16）．置き場はローカルの置き場とし，ヘッドの学習が終わったら消す．
- MoE のモデルでは，ブロック（と反復）ごとに各パッチトークンが選んだ k 個のエキスパートの番号（(領域, N, k)，uint8）も記録する．
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pathssl.bench import images as I
from pathssl.bench.encoders import Encoder, Tag


def region_images(regions: pd.DataFrame, tar_dir: Path):
    """表の順に (症例 ID, 番号, 中央の 224×224) を返す．"""
    for cid, g in regions.groupby("case_id", sort=True):
        imgs = I.read_region_tar(Path(tar_dir) / f"{cid}.tar")
        for idx in sorted(g["index"]):
            yield cid, int(idx), I.center(imgs[I.region_name(cid, int(idx))])


@torch.no_grad()
def extract_tokens(enc: Encoder, tag: Tag, regions: pd.DataFrame, tar_dir: Path, device: torch.device, batch: int = 256,
                   routes: bool = True) -> dict:
    """戻り値: ``{"case_id", "index", "patch" (領域, N, D) float16, "routes": {(ブロック, 反復): (領域, N, k) uint8}}``．"""
    moe = enc.module.moe_layers() if (routes and enc.kind == "vit") else []
    skip = enc.module.spec.n_prefix if moe else 0
    ids, idxs, patches = [], [], []
    routed: dict[tuple[int, int], list[np.ndarray]] = {}
    buf: list = []
    b = 0

    def run(items):
        nonlocal b
        x = I.to_input([im for _, _, im in items]).to(device)
        if moe:
            enc.module.set_route_recording(True, keep_topi=True)
        out = enc(x, tag, b)
        patches.append(out["patch"].half().cpu())
        if moe:
            got: dict[tuple[int, int], list] = {}
            for block, recs in enc.module.route_records():
                for rec in recs:
                    topi = rec.topi[:, skip:]
                    rows = rec.rows if rec.rows is not None else torch.arange(topi.shape[0], device=topi.device)
                    full = torch.empty((x.shape[0],) + tuple(topi.shape[1:]), dtype=torch.uint8, device=topi.device)
                    full[rows] = topi.to(torch.uint8)
                    got.setdefault((block, rec.iteration), []).append(full.cpu().numpy())
            for k, v in got.items():
                routed.setdefault(k, []).append(v[0] if len(v) == 1 else np.concatenate(v))
            enc.module.set_route_recording(False)
        b += 1

    for cid, idx, im in region_images(regions, tar_dir):
        ids.append(cid)
        idxs.append(idx)
        buf.append((cid, idx, im))
        if len(buf) == batch:
            run(buf)
            buf = []
    if buf:
        run(buf)
    return {"case_id": ids, "index": np.asarray(idxs), "patch": torch.cat(patches) if patches else torch.zeros(0),
            "routes": {k: np.concatenate(v) for k, v in routed.items()}}
