"""tar（USTAR）の書き出しと，WebDataset での読み戻し検査．

スライドごとの一時 tar とシャードは，どちらも同じ形式で書く: USTAR，``mtime`` 0，``uid``/``gid`` 0，``mode`` 0644，
メンバー名は ``<キー>.jpg``．中身が同じなら，いつ・どこで書いても tar のバイト列は同じになる．

- ``TarWriter``: 1 メンバーずつ追記し，本体の先頭のオフセット（あとから ``pread`` で取り出す位置）を返す．
- ``FdCache``: 読み出し用のファイル記述子の LRU（スライド数 × 倍率のファイルを開き続けない）．
- ``verify_shard``: WebDataset で読み戻して，キー・順序・大きさ・CRC32 が書いたものと一致することを確かめる．
"""

from __future__ import annotations

import io
import os
import tarfile
import zlib
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

BLOCK = tarfile.BLOCKSIZE  # 512
MAX_NAME = 100  # USTAR のメンバー名の長さ（接頭辞なし）


class ShardVerifyError(RuntimeError):
    """読み戻した内容が，書いたものと一致しない．"""


def member_size(data_size: int) -> int:
    """tar の中で 1 メンバーが占めるバイト数（ヘッダ 512 + 本体を 512 の倍数に切り上げ）．"""
    return BLOCK + ((data_size + BLOCK - 1) // BLOCK) * BLOCK


def member_name(key: str, ext: str = "jpg") -> str:
    if "." in key or "/" in key:
        raise ValueError(f"キーに '.' や '/' は使えない: {key!r}")
    name = f"{key}.{ext}"
    if len(name.encode("utf-8")) > MAX_NAME:
        raise ValueError(f"メンバー名が USTAR の上限（{MAX_NAME} バイト）を超える: {name!r}")
    return name


class TarWriter:
    """USTAR の tar を 1 つ書く．``add`` は本体の先頭のオフセットを返す．``close`` で終端を書き，``fsync`` して閉じる．"""

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)
        self._fh = open(self.path, "wb")
        self._tf = tarfile.open(fileobj=self._fh, mode="w", format=tarfile.USTAR_FORMAT)
        self.n_members = 0

    def add(self, name: str, data: bytes | memoryview) -> int:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        info.mtime = 0
        info.mode = 0o644
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        start = self._tf.offset
        self._tf.addfile(info, io.BytesIO(data))
        self.n_members += 1
        return start + BLOCK

    def close(self) -> None:
        if self._fh.closed:
            return
        try:
            self._tf.close()
            self._fh.flush()
            os.fsync(self._fh.fileno())
        finally:
            self._fh.close()

    def __enter__(self) -> TarWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:  # 途中で止まったら終端は書かずに閉じる（呼び出し側が書きかけのファイルを捨てる）
            self._fh.close()


class FdCache:
    """読み出し専用のファイル記述子の LRU．``read(path, offset, size)`` で ``pread`` する．"""

    def __init__(self, maxsize: int = 256) -> None:
        self.maxsize = maxsize
        self._fds: OrderedDict[str, int] = OrderedDict()

    def read(self, path: str | os.PathLike, offset: int, size: int) -> bytes:
        key = os.fspath(path)
        fd = self._fds.get(key)
        if fd is None:
            fd = os.open(key, os.O_RDONLY)
            self._fds[key] = fd
            while len(self._fds) > self.maxsize:
                _, old = self._fds.popitem(last=False)
                os.close(old)
        else:
            self._fds.move_to_end(key)
        data = os.pread(fd, size, offset)
        if len(data) != size:
            raise OSError(f"{key}: {offset} から {size} バイトを読めない（{len(data)} バイト）")
        return data

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()

    def __enter__(self) -> FdCache:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def crc32(data: bytes | memoryview) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def verify_shard(
    path: str | os.PathLike,
    keys: Sequence[str],
    sizes: Sequence[int],
    crcs: Sequence[int],
    *,
    tile_size: int | None = None,
    decode_samples: int = 3,
) -> int:
    """WebDataset で ``path`` を読み戻し，``keys`` の順に，キー・本体の大きさ・CRC32 が一致することを確かめる．

    全メンバーが ``jpg`` だけを持つこと，余りや不足がないことも見る．先頭・中ほど・末尾のメンバーは ``decode_samples`` 枚まで
    実際に JPEG として復号し，``tile_size`` が与えられればその正方形の RGB であることも確かめる．戻り値は読んだ件数．
    """
    import webdataset as wds

    n = len(keys)
    probe = set((sorted({0, n // 2, n - 1}) if n else [])[: max(decode_samples, 0)])
    count = 0
    try:
        dataset = wds.WebDataset(os.fspath(path), shardshuffle=False, empty_check=False)
        for sample in dataset:
            i = count
            if i >= n:
                raise ShardVerifyError(f"{path}: 想定（{n} 件）より多い")
            fields = sorted(k for k in sample if not k.startswith("__"))
            if fields != ["jpg"]:
                raise ShardVerifyError(f"{path}: {i} 番目 {sample.get('__key__')} のフィールドが想定外: {fields}")
            data = sample["jpg"]
            if sample["__key__"] != keys[i]:
                raise ShardVerifyError(f"{path}: {i} 番目のキーが違う: {sample['__key__']} != {keys[i]}")
            if len(data) != sizes[i]:
                raise ShardVerifyError(f"{path}: {keys[i]} の大きさが違う: {len(data)} != {sizes[i]}")
            if crc32(data) != crcs[i]:
                raise ShardVerifyError(f"{path}: {keys[i]} の CRC32 が違う")
            if i in probe:
                with Image.open(io.BytesIO(data)) as im:
                    im.load()
                    if im.mode != "RGB" or (tile_size is not None and im.size != (tile_size, tile_size)):
                        raise ShardVerifyError(f"{path}: {keys[i]} が {tile_size} px の RGB でない（{im.mode} {im.size}）")
            count += 1
    except ShardVerifyError:
        raise
    except Exception as e:  # noqa: BLE001  tar が壊れているなど
        raise ShardVerifyError(f"{path}: 読み戻せない（{type(e).__name__}: {e}）") from e
    if count != n:
        raise ShardVerifyError(f"{path}: 読めたのは {count} 件で，想定は {n} 件")
    return count
