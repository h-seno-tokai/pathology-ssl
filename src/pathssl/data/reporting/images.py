"""報告の QC 画像: ランダムに選んだタイルの格子と，サムネイルにマスクの値と選んだタイルの枠を重ねた図．"""

from __future__ import annotations

import io
import random
import tarfile

import pandas as pd
from PIL import Image, ImageDraw

from pathssl.data.core.hashing import sha256_int
from pathssl.data.core.layout import RunLayout
from pathssl.data.tiles.qc import overlay_classes

BOX_COLORS = {"m025": (255, 215, 0), "m050": (255, 120, 0), "m100": (230, 40, 40), "m200": (30, 30, 255)}


# --------------------------------------------------------------------------- 画像


def read_jpegs(layout: RunLayout, rows: pd.DataFrame) -> dict[str, bytes]:
    """タイルの行（split，magcode，shard，key）から JPEG のバイト列を取り出す．シャードごとに tar のヘッダだけを走査して引く．"""
    out: dict[str, bytes] = {}
    for (split, code, shard), g in rows.groupby(["split", "magcode", "shard"]):
        path = layout.shard_dir(split, code) / shard
        with tarfile.open(path) as tf:
            index = {m.name: m for m in tf.getmembers()}
            for key in g["key"]:
                f = tf.extractfile(index[key + ".jpg"])
                if f is not None:
                    out[key] = f.read()
    return out


def qc_grid(layout: RunLayout, tiles: pd.DataFrame, code: str, *, grid: int, tile_px: int, salt: str, max_shards: int = 8) -> Image.Image | None:
    """倍率 ``code`` のタイルから ``grid × grid`` 枚をランダムに選んで並べる（選ぶのは数個のシャードから．種は固定）．"""
    sub = tiles[tiles["magcode"] == code]
    if not len(sub):
        return None
    rng = random.Random(sha256_int(salt, "grid", code))
    n = min(grid * grid, len(sub))
    shard_ids = sorted(set(zip(sub["split"], sub["shard"])))
    chosen_shards = set(rng.sample(shard_ids, min(max_shards, len(shard_ids))))
    pool = sub[[(s, sh) in chosen_shards for s, sh in zip(sub["split"], sub["shard"])]]
    idx = sorted(rng.sample(range(len(pool)), min(n, len(pool))))
    rows = pool.iloc[idx]
    data = read_jpegs(layout, rows)
    gap = 4
    canvas = Image.new("RGB", (grid * tile_px + (grid + 1) * gap, grid * tile_px + (grid + 1) * gap), (30, 30, 30))
    for i, key in enumerate(rows["key"]):
        im = Image.open(io.BytesIO(data[key])).convert("RGB").resize((tile_px, tile_px), Image.LANCZOS)
        r, c = divmod(i, grid)
        canvas.paste(im, (gap + c * (tile_px + gap), gap + r * (tile_px + gap)))
    return canvas


def overlay_slide(layout: RunLayout, tiles: pd.DataFrame, slide: pd.Series) -> Image.Image | None:
    """サムネイルに，マスクの値（色）と，このスライドの選んだタイルの枠（倍率ごとの色）を重ねる．"""
    sid = slide["slide_id"]
    thumb_path, cls_path = layout.qc_thumb(sid), layout.qc_classes(sid)
    if not (thumb_path.exists() and cls_path.exists()):
        return None
    thumb = Image.open(thumb_path).convert("RGB")
    classes = Image.open(cls_path)
    base = overlay_classes(thumb, classes)
    scale = thumb.size[0] / float(slide["width"])
    draw = ImageDraw.Draw(base)
    sub = tiles[tiles["slide_id"] == sid]
    for code in BOX_COLORS:
        for r in sub[sub["magcode"] == code].itertuples():
            x0, y0 = r.x * scale, r.y * scale
            draw.rectangle([x0, y0, x0 + r.side0 * scale, y0 + r.side0 * scale], outline=BOX_COLORS[code], width=1)
    # 左: サムネイル（そのまま），右: マスクと枠
    canvas = Image.new("RGB", (thumb.size[0] * 2 + 6, thumb.size[1]), (30, 30, 30))
    canvas.paste(thumb, (0, 0))
    canvas.paste(base, (thumb.size[0] + 6, 0))
    return canvas


def pick_overlay_slides(slides: pd.DataFrame, n: int, salt: str) -> list[pd.Series]:
    """タイル化の済んだスライドから，ハッシュ順に（できるだけ違うプロジェクトから）``n`` 枚．"""
    tiled = slides[slides["run_status"] == "tiled"]
    order = sorted(tiled.index, key=lambda i: (sha256_int(salt, "overlay", tiled.loc[i, "slide_id"]), tiled.loc[i, "slide_id"]))
    chosen, seen = [], set()
    for i in order:
        if tiled.loc[i, "project"] not in seen:
            chosen.append(i)
            seen.add(tiled.loc[i, "project"])
        if len(chosen) == n:
            break
    for i in order:
        if len(chosen) >= n:
            break
        if i not in chosen:
            chosen.append(i)
    return [tiled.loc[i] for i in chosen[:n]]


def jpeg_bytes_of(img: Image.Image, quality: int = 88) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()
