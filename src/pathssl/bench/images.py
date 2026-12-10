"""スライドからの読み出しと，モデルへの入力．

- タイル: ``read_region((x, y), 0, (448, 448))`` で読み，白に重ねて RGB にし，PIL の LANCZOS で 224×224 に縮小する（保存しない）．
- 領域: 周りを含めた 288×288（``(x - 32, y - 32)`` から）を 1 回だけ読み，白に重ねて RGB にして PNG（可逆）で保存する．
  openslide の画像に付く ICC プロファイルは PNG に埋め込まない（``icc_profile=None``．色の変換もしない）．
  モデルにはその中央の 224×224 を入れる．
- 入力: 0〜1 にして ImageNet の平均と標準偏差で標準化する．JPEG などの非可逆の圧縮は通さない．
"""

from __future__ import annotations

import io
import tarfile
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from pathssl.bench.grid import REGION_L0, REGION_PAD, TILE_L0
from pathssl.data.tiles.slide import to_rgb_on_white

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
INPUT = 224
REGION_SIDE = REGION_L0 + 2 * REGION_PAD


def read_tile(slide, x: int, y: int) -> Image.Image:
    img = to_rgb_on_white(slide.read_region((int(x), int(y)), 0, (TILE_L0, TILE_L0)))
    return img.resize((INPUT, INPUT), Image.LANCZOS)


def read_region(slide, x: int, y: int) -> Image.Image:
    return to_rgb_on_white(slide.read_region((int(x) - REGION_PAD, int(y) - REGION_PAD), 0, (REGION_SIDE, REGION_SIDE)))


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", icc_profile=None)
    return buf.getvalue()


def center(img: Image.Image) -> Image.Image:
    """288×288 の領域の中央の 224×224．"""
    return img.crop((REGION_PAD, REGION_PAD, REGION_PAD + INPUT, REGION_PAD + INPUT))


def to_input(images: Sequence[Image.Image]) -> Tensor:
    """PIL の RGB の列 → 標準化した (B, 3, H, W) の float32．"""
    a = np.stack([np.asarray(im.convert("RGB"), dtype=np.uint8) for im in images])
    x = torch.from_numpy(a).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std


def region_name(case_id: str, index: int) -> str:
    return f"{case_id}_{index:04d}.png"


def write_region_tar(path: Path, items: Iterable[tuple[str, bytes]]) -> None:
    """``(名前, PNG のバイト列)`` を tar に書く（途中で止まっても壊れたファイルを残さない）．"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as tf:
        for name, data in items:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    tmp.replace(path)


def read_region_tar(path: Path) -> dict[str, Image.Image]:
    out = {}
    with tarfile.open(path) as tf:
        for m in tf.getmembers():
            if m.isfile():
                out[m.name] = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
    return out
