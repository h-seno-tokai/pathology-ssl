import io
import os
import tarfile

import pytest
from PIL import Image

from pathssl.data.shards.tario import FdCache, ShardVerifyError, TarWriter, crc32, member_name, member_size, verify_shard


def jpeg(color, size=32):
    b = io.BytesIO()
    Image.new("RGB", (size, size), color).save(b, "JPEG", quality=90)
    return b.getvalue()


def write_tar(path, items):
    offsets = []
    with TarWriter(path) as tw:
        for name, data in items:
            offsets.append(tw.add(name, data))
    return offsets


def test_member_size_counts_header_and_padding():
    assert member_size(0) == 512 and member_size(1) == 1024 and member_size(512) == 1024 and member_size(513) == 1536


def test_member_name_rejects_dots_slashes_and_long_names():
    assert member_name("abc_m050_1_2") == "abc_m050_1_2.jpg"
    for bad in ("a.b", "a/b"):
        with pytest.raises(ValueError):
            member_name(bad)
    with pytest.raises(ValueError):
        member_name("x" * 100)


def test_tar_is_plain_ustar_with_fixed_metadata_and_offsets_point_at_the_data(tmp_path):
    items = [(f"k{i}.jpg", os.urandom(100 + 37 * i)) for i in range(6)]
    p = tmp_path / "a.tar"
    offsets = write_tar(p, items)
    with open(p, "rb") as fh:
        for (_, data), off in zip(items, offsets):
            fh.seek(off)
            assert fh.read(len(data)) == data
    for off in [o - 512 for o in offsets]:  # どのヘッダも POSIX ustar（GNU や PAX の拡張ヘッダではない）
        assert p.read_bytes()[off + 257 : off + 265] == b"ustar\x0000"
    with tarfile.open(p) as tf:
        members = tf.getmembers()
        assert [m.name for m in members] == [n for n, _ in items]
        for m in members:
            assert (m.mtime, m.uid, m.gid, m.mode, m.uname, m.gname, m.type) == (0, 0, 0, 0o644, "", "", tarfile.REGTYPE)
    # 内容が同じなら書き込みの日時に依らず同じバイト列
    q = tmp_path / "b.tar"
    write_tar(q, items)
    assert p.read_bytes() == q.read_bytes()


def test_fd_cache_reads_and_evicts_without_leaking_descriptors(tmp_path):
    paths = []
    for i in range(5):
        p = tmp_path / f"f{i}.bin"
        p.write_bytes(bytes([i]) * 1000)
        paths.append(p)
    with FdCache(maxsize=2) as cache:
        for _ in range(3):
            for i, p in enumerate(paths):
                assert cache.read(p, 10, 20) == bytes([i]) * 20
        assert len(cache._fds) == 2
        with pytest.raises(OSError):
            cache.read(paths[0], 990, 50)
    assert len(cache._fds) == 0


def make_shard(tmp_path, n=7):
    items = [(f"slide_m050_{i}_{i * 3}", jpeg((i * 30 % 255, 100, 50))) for i in range(n)]
    p = tmp_path / "s.tar"
    write_tar(p, [(k + ".jpg", d) for k, d in items])
    keys = [k for k, _ in items]
    return p, keys, [len(d) for _, d in items], [crc32(d) for _, d in items]


def test_verify_shard_accepts_what_was_written(tmp_path):
    p, keys, sizes, crcs = make_shard(tmp_path)
    assert verify_shard(p, keys, sizes, crcs, tile_size=32) == len(keys)


@pytest.mark.parametrize("what", ["key", "size", "crc", "count_less", "count_more", "not_tar", "tile_size"])
def test_verify_shard_detects_mismatches(tmp_path, what):
    p, keys, sizes, crcs = make_shard(tmp_path)
    kw = {"tile_size": 32}
    if what == "key":
        keys[3] = "other"
    elif what == "size":
        sizes[2] += 1
    elif what == "crc":
        crcs[5] ^= 1
    elif what == "count_less":
        keys, sizes, crcs = keys[:-1], sizes[:-1], crcs[:-1]
    elif what == "count_more":
        keys, sizes, crcs = keys + ["x"], sizes + [1], crcs + [0]
    elif what == "not_tar":
        p.write_bytes(os.urandom(5000))
    elif what == "tile_size":
        kw = {"tile_size": 64}
    with pytest.raises(ShardVerifyError):
        verify_shard(p, keys, sizes, crcs, **kw)


def test_verify_shard_rejects_members_with_other_extensions(tmp_path):
    items = [("a_m050_1_1.jpg", jpeg((1, 2, 3))), ("a_m050_1_1.txt", b"x")]
    p = tmp_path / "s.tar"
    write_tar(p, items)
    d = items[0][1]
    with pytest.raises(ShardVerifyError, match="フィールド"):
        verify_shard(p, ["a_m050_1_1"], [len(d)], [crc32(d)])


def test_verify_shard_of_an_empty_list(tmp_path):
    p = tmp_path / "e.tar"
    write_tar(p, [])
    assert verify_shard(p, [], [], []) == 0
