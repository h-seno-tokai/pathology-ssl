"""評価の試験の合成のデータ（試験と評価の回帰の基準が共有する）．"""

import io
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from tests.data.support.tiff_builder import build_pyramid_svs

REPO = Path(__file__).resolve().parents[2]
N_CASES = 12
TINY = {"width": 64, "depth": 2, "heads": 2}


def bench_world(root: Path):
    """合成のスライド 12 例と，3 つの小さいモデルの設定（``configs/bench`` の共通の値に重ねる）を root に作る．"""
    svs, _ = build_pyramid_svs(2048, 2048, mpp=0.25, seed=0, factors=(1, 4))
    (root / "slides").mkdir()
    (root / "masks" / "records").mkdir(parents=True)
    (root / "masks" / "mask_qc").mkdir()
    ids = [f"case{i:02d}" for i in range(N_CASES)]
    for i, cid in enumerate(ids):
        (root / "slides" / f"{cid}.svs").write_bytes(svs)
        m = np.ones((512, 512), np.uint8)
        if i == 0:
            m[:, :400] = 7  # 背景が多い症例（タイルの候補が足りない）
        Image.fromarray(m).save(root / "masks" / "mask_qc" / f"{cid}.png")
        rec = {"slide_props": {"mpp0": 0.25, "W0": 2048, "H0": 2048, "openslide.mpp-x": "0.25", "aperio.Date": "03/01/2022"},
               "artifact_10x": {"mask": f"mask_qc/{cid}.png", "mpp": 1.0, "size": [512, 512]}}
        (root / "masks" / "records" / f"{cid}.json").write_text(json.dumps(rec))
    pd.DataFrame({"case_id": ids, "label": ["x", "y"] * (N_CASES // 2)}).to_csv(root / "labels.csv", index=False)
    pd.DataFrame({"case_id": [ids[3]]}).to_csv(root / "exclude.csv", index=False)
    shutil.copy(REPO / "configs" / "bench" / "base.yaml", root / "base.yaml")
    cfg = {"paths": {"labels": str(root / "labels.csv"), "exclude": str(root / "exclude.csv"),
                     "records": str(root / "masks" / "records"), "slides": str(root / "slides"), "work": str(root / "work"),
                     "local": str(root / "work"), "stage": str(root / "stage")},
           "models": [{"name": "tiny", "preset": "D12", "model": TINY},
                      {"name": "tinyR", "preset": "R18", "model": {**TINY, "depth": 3,
                                                                    "recurrent": {"prelude": 1, "core": 1, "coda": 1}},
                       "iters": [1, 2]},
                      {"name": "tinyM", "preset": "M12", "model": {**TINY, "moe_blocks": [1],
                                                                   "moe": {"expert_hidden": 32, "shared_hidden": 32}}}],
           "classes": ["y", "x"], "count_targets": ["n_a", "n_b"], "routing": {"object_types": 3},
           "extract": {"tiles": 4, "regions": 3, "batch": 3, "save_every": 2, "ahead": 2, "workers": 2, "hook": None},
           "cls": {"seeds": 1, "settings": {"lr": 1e-3, "weight_decay": 0.01, "batch": 4, "max_epochs": 3, "patience": 2}},
           "count": {"seeds": 1, "settings": {"lr": 1e-3, "weight_decay": 0.01, "batch": 8, "epochs": 2}},
           "summary": {"pairs": [["tiny", "tinyR_r2"]]}}
    (root / "run.yaml").write_text(yaml.safe_dump(cfg))
    return root, ids


def nuclei_data(seed=0):
    """細胞核の種類の評価の合成のデータ（画像 8 枚，症例 4，種類 3）．"""
    rng = np.random.default_rng(seed)
    classes = ["a", "b", "c"]
    images, nuclei, pix, off = [], [], [], [0]
    cases = ["k0", "k1", "k2", "k3"]
    for ii in range(8):
        im = rng.integers(0, 30, (64, 64, 3)).astype(np.uint8)
        for j in range(6):
            c = int(rng.integers(0, 3))
            top, left = int(rng.integers(4, 52)), int(rng.integers(4, 52))
            im[top:top + 8, left:left + 8, c] = 250
            rr, cc = np.mgrid[top:top + 8, left:left + 8]
            p = np.stack([rr.ravel(), cc.ravel()], 1).astype(np.int16)
            pix.append(p)
            off.append(off[-1] + len(p))
            nuclei.append({"image": ii, "nucleus": j, "case": cases[ii % 4], "label": c, "cy": top + 3.5,
                           "cx": left + 3.5, "left": left, "right": left + 7, "top": top, "bottom": top + 7})
        images.append(im)
    keys = nuclei[0].keys()
    return {"classes": classes, "images": np.stack(images), "image_names": [f"i{i}" for i in range(8)],
            "image_case": [cases[i % 4] for i in range(8)], "nuclei": {k: [n[k] for n in nuclei] for k in keys},
            "pix_off": np.asarray(off), "pix": np.concatenate(pix)}


def fake_segpath_mini(path: Path) -> None:
    """SegPath の軽い評価の組の合成のデータ（4 枚．左半分が陽性で赤い）．"""
    g = torch.Generator().manual_seed(0)
    n = 4
    imgs = torch.randint(0, 60, (n, 3, 224, 224), generator=g, dtype=torch.uint8)
    masks = np.zeros((n, 224, 224), bool)
    masks[:, :, :112] = True
    imgs[:, 0, :, :112] += 150  # 陽性は赤い
    yx = torch.from_numpy(np.stack(np.meshgrid(np.arange(0, 224, 28), np.arange(0, 224, 28), indexing="ij"), -1)
                          .reshape(-1, 2)).to(torch.int16).expand(2, -1, -1).contiguous()
    torch.save({"images": imgs, "split": torch.tensor([0, 0, 1, 2], dtype=torch.int8),
                "train_yx": yx, "train_label": torch.from_numpy(masks[:2][:, yx[0, :, 0].long(), yx[0, :, 1].long()]
                                                                .astype(np.uint8)),
                "mask_bits": torch.from_numpy(np.packbits(masks[2:], axis=-1))}, path)


def _png(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(a).save(b, format="PNG")
    return b.getvalue()


def segpath_archive(tmp_path, n=6):
    """SegPath の 1 つの課題（ab_Type）の合成の圧縮ファイルと ab_fileinfo.csv（元の画像 n 枚．984 × 984，陽性は赤い）．"""
    rng = np.random.default_rng(0)
    rows, members = [], []
    for i in range(n):
        base = f"ab_Type_{10 + i % 3}_{1000 * i:06d}_{2000:06d}"
        m = np.zeros((984, 984), np.uint8)
        for _ in range(30):
            y, x = rng.integers(0, 940, 2)
            m[y:y + 40, x:x + 40] = 1
        img = rng.integers(0, 60, (984, 984, 3)).astype(np.uint8)
        img[m > 0, 0] = 220  # 陽性は赤い
        split = ["train", "train", "train", "val", "test", "test"][i]
        for kind, a in (("HE", img), ("mask", m)):
            members.append((f"ab_Type/{base}_{kind}.png", _png(a)))
            rows.append({"antibody": "ab", "filename": f"ab_Type/{base}_{kind}.png", "train_val_test": split})
    arc = tmp_path / "ab_Type.tar.gz"
    with tarfile.open(arc, "w:gz") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    pd.DataFrame(rows).to_csv(tmp_path / "ab_fileinfo.csv", index=False)
    return arc
