"""シャード．バッチのスライドごとの一時出力を，種を決めた順序で混ぜながら約 1 GB の tar に流し込み，読み戻して検査する．

バッチ・分割（split）・倍率（magcode）ごとに:

1. スライドごとの ``tiles.parquet`` から，その分割・倍率のタイルの行を集める（``(slide_id, y, x)`` の順に並べてから混ぜるので，
   スライドを処理した順や並列の状況に依らない）．
2. ``sha256(混ぜの種|バッチ|split|magcode)`` から作った PCG64 の生の 64 bit をキーに並べ替える（numpy の版に依らない）．全スライドのタイルが混ざる．
3. 合計の大きさを ``shards.target_bytes`` で割って（四捨五入）シャード数を決め，累積の大きさで等分に切る（約 1 GB ずつ）．
4. シャードごとに，スライドごとの tar から ``pread`` で 1 枚ずつ取り出して書く（バッチの画像は 1 度にメモリに載せない）．
   ``.part`` に書き，WebDataset で読み戻して（件数・キー・順序・大きさ・CRC32，数枚は復号まで）合えば置き換える．
5. タイルの Parquet（行の順がシャードの中の順）を書く．

出力は ``shards/<split>/<magcode>/<split>-<magcode>-b<バッチ:03d>-<連番:04d>.tar`` と
``tiles/<split>/<magcode>/b<バッチ:03d>.parquet``．同じバッチをやり直すときは，このバッチの出力を先に消す．
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pathssl.data.core.files import atomic_write_parquet
from pathssl.data.core.hashing import sha256_int
from pathssl.data.core.layout import SPLITS, RunLayout, batch_name, shard_name
from pathssl.data.core.log import get_logger
from pathssl.data.shards import tario

_log = get_logger("shards")

TILE_META_COLUMNS = (
    "key", "shard", "split", "magcode", "target_mpp", "slide_id", "slide_barcode", "patient_id", "project", "x", "y", "side0",
    "level", "level_mpp", "mpp0", "tissue_frac", "artifact_frac", "background_frac", "jpeg_bytes",
)


@dataclass(frozen=True)
class SlideSource:
    """バッチの中のタイル化の済んだスライド．``tmp_dir`` に ``tiles.parquet`` と ``<magcode>.tar`` がある．"""

    slide_id: str
    slide_barcode: str
    patient_id: str
    project: str
    split: str
    tmp_dir: Path


@dataclass
class ShardInfo:
    name: str
    n_tiles: int
    bytes: int


@dataclass
class GroupResult:
    split: str
    magcode: str
    n_tiles: int
    jpeg_bytes: int
    shards: list[ShardInfo]
    seconds: float

    def to_json(self) -> dict[str, Any]:
        return {
            "split": self.split, "magcode": self.magcode, "n_tiles": self.n_tiles, "jpeg_bytes": self.jpeg_bytes,
            "n_shards": len(self.shards), "shard_bytes": sum(s.bytes for s in self.shards), "seconds": round(self.seconds, 2),
            "shards": [{"name": s.name, "n_tiles": s.n_tiles, "bytes": s.bytes} for s in self.shards],
        }


# --------------------------------------------------------------------------- 並べ方・切り方


def shuffle_keys(n: int, salt: str, batch: int, split: str, magcode: str) -> np.ndarray:
    """``n`` 件の並べ替えのキー（PCG64 の生の 64 bit．種は ``sha256(salt|バッチ|split|magcode)``）．"""
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    bitgen = np.random.PCG64(np.random.SeedSequence(sha256_int(salt, batch_name(batch), split, magcode)))
    return bitgen.random_raw(n)


def shuffled_order(n: int, salt: str, batch: int, split: str, magcode: str) -> np.ndarray:
    return np.argsort(shuffle_keys(n, salt, batch, split, magcode), kind="stable")


def balanced_cuts(sizes: Sequence[int] | np.ndarray, target_bytes: int) -> list[int]:
    """タイルの大きさ（tar の中で占めるバイト数）の列を，約 ``target_bytes`` ずつのシャードに切る．各シャードの末尾の添字（排他的）のリスト．

    シャード数は ``round(合計 / target_bytes)``（最低 1，件数以下）．累積の大きさが合計の ``i / n`` を超えた所で切るので，大きさはほぼ等しい．
    どのシャードも 1 件以上を持つ．
    """
    sz = np.asarray(sizes, dtype=np.int64)
    n_items = len(sz)
    if n_items == 0:
        return []
    total = int(sz.sum())
    n = int(min(max(1, round(total / max(int(target_bytes), 1))), n_items))
    cum = np.cumsum(sz)
    ends: list[int] = []
    prev = 0
    for i in range(1, n):
        k = int(np.searchsorted(cum, total * i / n, side="left")) + 1
        k = max(k, prev + 1)  # 空のシャードを作らない
        k = min(k, n_items - (n - i))  # 後ろのシャードに 1 件ずつ残す
        ends.append(k)
        prev = k
    ends.append(n_items)
    return ends


# --------------------------------------------------------------------------- 集める


def gather_group(sources: Sequence[SlideSource], split: str, magcode: str) -> pd.DataFrame:
    """``split`` のスライドの ``magcode`` のタイルの行（スライドの情報と tar のパスつき）．``(slide_id, y, x)`` の順．"""
    frames = []
    for s in sources:
        if s.split != split:
            continue
        df = pd.read_parquet(s.tmp_dir / "tiles.parquet")
        df = df[df["magcode"] == magcode]
        if not len(df):
            continue
        df = df.copy()
        df["slide_id"] = s.slide_id
        df["slide_barcode"] = s.slide_barcode
        df["patient_id"] = s.patient_id
        df["project"] = s.project
        df["split"] = split
        df["tar_path"] = [str(s.tmp_dir / t) for t in df["tar"]]
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=[*TILE_META_COLUMNS, "tar_path", "offset"])
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["slide_id", "y", "x"], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- 書く


def clear_group_outputs(layout: RunLayout, split: str, magcode: str, batch: int) -> int:
    """このバッチのこの分割・倍率の出力（シャードと途中のファイル，タイルの Parquet）を消す．消したファイル数を返す．"""
    n = 0
    d = layout.shard_dir(split, magcode)
    if d.is_dir():
        for p in d.glob(f"{split}-{magcode}-{batch_name(batch)}-*.tar*"):
            p.unlink(missing_ok=True)
            n += 1
    tp = layout.tiles_path(split, magcode, batch)
    if tp.exists():
        tp.unlink()
        n += 1
    return n


def write_group(
    layout: RunLayout,
    df: pd.DataFrame,
    split: str,
    magcode: str,
    batch: int,
    *,
    target_bytes: int,
    salt: str,
    tile_size: int | None = 392,
) -> GroupResult:
    """1 つのグループ（バッチ・split・magcode）を混ぜてシャードに書き，検査し，タイルの Parquet を書く．"""
    t0 = time.monotonic()
    clear_group_outputs(layout, split, magcode, batch)
    n = len(df)
    if n == 0:
        return GroupResult(split, magcode, 0, 0, [], 0.0)
    df = df.iloc[shuffled_order(n, salt, batch, split, magcode)].reset_index(drop=True)
    sizes = np.array([tario.member_size(int(b)) for b in df["jpeg_bytes"]], dtype=np.int64)
    ends = balanced_cuts(sizes, target_bytes)
    out_dir = layout.shard_dir(split, magcode)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = df["key"].tolist()
    jpeg_bytes = df["jpeg_bytes"].astype(int).tolist()
    tar_paths = df["tar_path"].tolist()
    offsets = df["offset"].astype(int).tolist()
    shard_col = [""] * n
    infos: list[ShardInfo] = []
    start = 0
    with tario.FdCache() as fds:
        for idx, end in enumerate(ends):
            name = shard_name(split, magcode, batch, idx)
            final = out_dir / name
            part = out_dir / (name + ".part")
            crcs: list[int] = []
            try:
                with tario.TarWriter(part) as tw:
                    for i in range(start, end):
                        data = fds.read(tar_paths[i], offsets[i], jpeg_bytes[i])
                        tw.add(tario.member_name(keys[i]), data)
                        crcs.append(tario.crc32(data))
                tario.verify_shard(part, keys[start:end], jpeg_bytes[start:end], crcs, tile_size=tile_size)
                os.replace(part, final)
            finally:
                part.unlink(missing_ok=True)
            for i in range(start, end):
                shard_col[i] = name
            infos.append(ShardInfo(name, end - start, final.stat().st_size))
            start = end
    df["shard"] = shard_col
    meta = df[list(TILE_META_COLUMNS)].copy()
    for col, dtype in (("x", "int64"), ("y", "int64"), ("level", "int32"), ("jpeg_bytes", "int32"),
                       ("tissue_frac", "float32"), ("artifact_frac", "float32"), ("background_frac", "float32")):
        meta[col] = meta[col].astype(dtype)
    atomic_write_parquet(meta, layout.tiles_path(split, magcode, batch))
    return GroupResult(split, magcode, n, int(sum(jpeg_bytes)), infos, time.monotonic() - t0)


def merge_batch(
    layout: RunLayout,
    batch: int,
    sources: Sequence[SlideSource],
    codes: Sequence[str],
    *,
    target_bytes: int,
    salt: str,
    tile_size: int | None = 392,
) -> list[GroupResult]:
    """バッチのすべての（split，magcode）を書く．戻り値はグループごとの結果（タイルがなければ含めない）．"""
    results: list[GroupResult] = []
    for split in SPLITS:
        for code in codes:
            df = gather_group(sources, split, code)
            if not len(df):
                clear_group_outputs(layout, split, code, batch)
                continue
            res = write_group(layout, df, split, code, batch, target_bytes=target_bytes, salt=salt, tile_size=tile_size)
            _log.info(
                "%s %s %s: タイル %d 枚（JPEG %.2f GB）→ シャード %d 個（%.1f 秒）",
                batch_name(batch), split, code, res.n_tiles, res.jpeg_bytes / 1e9, len(res.shards), res.seconds,
            )
            results.append(res)
    return results
