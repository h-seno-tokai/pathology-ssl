"""確認用の画像: サムネイルにマスクの値を色で重ねた図と，位置合わせに失敗したスライドの並べた PNG，報告の重ね合わせに使うサムネイルとマスクの値の保存．"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

from pathssl.data.core.files import atomic_write_bytes
from pathssl.data.masks import geometry
from pathssl.data.tiles.align import AlignResult

# マスクの値の表示色（報告・位置合わせの確認図）: 1 組織 / 2 ひだ / 3 暗い点・異物 / 4 ペン / 5 縁・気泡 / 6 ピンぼけ / 7 背景 / 0 余白
CLASS_COLORS = {
    1: (60, 200, 90),
    2: (240, 200, 40),
    3: (230, 60, 60),
    4: (60, 100, 240),
    5: (200, 90, 220),
    6: (60, 210, 220),
}


def overlay_classes(thumb: Image.Image, classes: Image.Image, alpha: float = 0.45) -> Image.Image:
    """サムネイルにマスクの値を色で重ねる（背景は重ねない，余白は灰色）．"""
    arr = np.asarray(thumb.convert("RGB")).astype(np.float32)
    cls = np.asarray(classes.resize(thumb.size, Image.NEAREST))
    out = arr.copy()
    for v, color in CLASS_COLORS.items():
        m = cls == v
        out[m] = (1 - alpha) * arr[m] + alpha * np.array(color, dtype=np.float32)
    pad = cls == geometry.BACKGROUND_PAD
    out[pad] = 0.5 * arr[pad] + 0.5 * 128.0
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), "RGB")


def render_misaligned(res: AlignResult, path: str | os.PathLike, *, panel: int = 400) -> None:
    """位置合わせに失敗したスライドの確認図: [サムネイル | マスクを重ねたもの | 画像の組織（赤）とマスクの非背景（青），両方（白）]．"""
    import io

    thumb, classes = res.thumb, res.classes
    assert thumb is not None and classes is not None and res.img_tissue is not None and res.mask_nonbg is not None
    vv, vu = res.mask_nonbg.shape
    cmp_img = np.zeros((res.img_tissue.shape[0], res.img_tissue.shape[1], 3), dtype=np.uint8)
    a = res.img_tissue
    b = np.zeros_like(a)
    b[:vv, :vu] = res.mask_nonbg
    cmp_img[a & ~b] = (230, 60, 60)
    cmp_img[b & ~a] = (60, 100, 240)
    cmp_img[a & b] = (255, 255, 255)
    panels = [thumb.convert("RGB"), overlay_classes(thumb, classes), Image.fromarray(cmp_img, "RGB")]
    scale = panel / max(thumb.size)
    size = (max(1, round(thumb.size[0] * scale)), max(1, round(thumb.size[1] * scale)))
    canvas = Image.new("RGB", (size[0] * 3 + 8, size[1]), (40, 40, 40))
    for i, p in enumerate(panels):
        canvas.paste(p.resize(size, Image.BILINEAR), (i * (size[0] + 4), 0))
    buf = io.BytesIO()
    canvas.save(buf, "PNG", optimize=True)
    atomic_write_bytes(path, buf.getvalue())


def save_qc(res: AlignResult, thumb_path: str | os.PathLike, classes_path: str | os.PathLike) -> None:
    """報告の重ね合わせに使うサムネイル（JPEG）とマスクの値（PNG）を残す．"""
    import io

    assert res.thumb is not None and res.classes is not None
    buf = io.BytesIO()
    res.thumb.convert("RGB").save(buf, "JPEG", quality=85)
    atomic_write_bytes(thumb_path, buf.getvalue())
    buf = io.BytesIO()
    res.classes.save(buf, "PNG", optimize=True)
    atomic_write_bytes(classes_path, buf.getvalue())
