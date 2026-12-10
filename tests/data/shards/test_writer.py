import hashlib
import io
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import webdataset as wds
from PIL import Image

from pathssl.data.core.layout import RunLayout
from pathssl.data.shards import tario, writer
from pathssl.data.shards.writer import SlideSource, balanced_cuts, merge_batch, shuffled_order, write_group


def jpeg(seed, size=392):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
    b = io.BytesIO()
    Image.fromarray(arr, "RGB").save(b, "JPEG", quality=90, subsampling="4:2:0")
    return b.getvalue()


def make_slide_outputs(root: Path, slide_id: str, tiles: dict[str, list[tuple[int, int]]], *, seed=0, tile_size=64):
    """タイル化の出力（<magcode>.tar と tiles.parquet）を作る．画像は小さくてよい（tile_size px）．"""
    d = root / slide_id
    d.mkdir(parents=True)
    rows, blobs = [], {}
    for code, positions in tiles.items():
        with tario.TarWriter(d / f"{code}.tar") as tw:
            for x, y in positions:
                key = f"{slide_id}_{code}_{x}_{y}"
                data = jpeg(zlib.crc32(key.encode()) % 10_000 + seed, tile_size)
                off = tw.add(tario.member_name(key), data)
                blobs[key] = data
                rows.append(
                    {
                        "key": key, "magcode": code, "target_mpp": {"m025": 0.25, "m050": 0.5}.get(code, 1.0), "x": x, "y": y, "side0": 392.0,
                        "level": 0, "level_mpp": 0.25, "mpp0": 0.25, "tissue_frac": 0.8, "artifact_frac": 0.1, "background_frac": 0.1,
                        "jpeg_bytes": len(data), "tar": f"{code}.tar", "offset": off,
                    }
                )
    pd.DataFrame(rows).to_parquet(d / "tiles.parquet")
    return blobs


def build_sources(tmp_path, n_slides=6, per_code=40, codes=("m025", "m050"), splits=("pretrain", "holdout")):
    """スライド n_slides 枚（split は交互）に，各倍率 per_code 枚のタイルを持たせる．"""
    root = tmp_path / "tmp"
    sources, blobs = [], {}
    for i in range(n_slides):
        sid = f"slide-{i:02d}"
        tiles = {c: [(100 * j, 100 * (i + 1)) for j in range(per_code + i)] for c in codes}
        blobs.update(make_slide_outputs(root, sid, tiles, seed=i))
        sources.append(SlideSource(sid, f"TCGA-AA-{i:04d}-01Z-00-DX1", f"TCGA-AA-{i:04d}", "TCGA-ABC" if i % 2 else "TCGA-DEF", splits[i % len(splits)], root / sid))
    return sources, blobs


def layout_of(tmp_path):
    return RunLayout(base=tmp_path / "out", root=tmp_path / "out")


def read_shard(path):
    return [(s["__key__"], s["jpg"]) for s in wds.WebDataset(str(path), shardshuffle=False)]


# --------------------------------------------------------------------------- 切り方・並べ方


def test_balanced_cuts_split_by_cumulative_size_into_nearly_equal_shards():
    sizes = [1000] * 100  # 合計 100,000
    assert balanced_cuts(sizes, 25_000) == [25, 50, 75, 100]
    assert balanced_cuts(sizes, 1_000_000) == [100]  # 目標より小さければ 1 つ
    assert balanced_cuts(sizes, 40_000) == [50, 100]  # round(2.5) = 2（四捨五入は偶数丸め）
    assert balanced_cuts([], 10) == []
    assert balanced_cuts([5000], 100) == [1]  # 件数より多くは切らない
    uneven = list(np.random.default_rng(0).integers(500, 1500, size=1000))
    ends = balanced_cuts(uneven, 100_000)
    chunk = [int(np.sum(uneven[a:b])) for a, b in zip([0, *ends[:-1]], ends)]
    assert len(ends) == round(sum(uneven) / 100_000) and max(chunk) - min(chunk) < 3000  # 切り口の前後で最大 1 件ぶん（1500）ずつ
    assert all(b > a for a, b in zip([0, *ends[:-1]], ends)) and ends[-1] == 1000


def test_balanced_cuts_never_makes_an_empty_shard_even_with_one_huge_item():
    ends = balanced_cuts([10, 10, 1_000_000, 10, 10], 250_000)
    starts = [0, *ends[:-1]]
    assert ends[-1] == 5 and all(b > a for a, b in zip(starts, ends))


def test_shuffle_is_deterministic_and_changes_with_each_input():
    base = shuffled_order(1000, "salt", 3, "pretrain", "m050")
    assert shuffled_order(1000, "salt", 3, "pretrain", "m050").tolist() == base.tolist()
    assert sorted(base.tolist()) == list(range(1000))
    for args in (("salt2", 3, "pretrain", "m050"), ("salt", 4, "pretrain", "m050"), ("salt", 3, "holdout", "m050"), ("salt", 3, "pretrain", "m025")):
        assert shuffled_order(1000, *args).tolist() != base.tolist()
    # 先頭 n 件の並びは件数に依らない（入れ子）
    assert shuffled_order(500, "salt", 3, "pretrain", "m050").tolist() == [i for i in base.tolist() if i < 500]


# --------------------------------------------------------------------------- 書き出し・読み戻し


def test_shard_roundtrip_keys_count_and_bytes_match_the_parquet(tmp_path):
    sources, blobs = build_sources(tmp_path)
    layout = layout_of(tmp_path)
    results = merge_batch(layout, 7, sources, ["m025", "m050"], target_bytes=20_000, salt="s", tile_size=64)
    assert {(r.split, r.magcode) for r in results} == {(s, c) for s in ("pretrain", "holdout") for c in ("m025", "m050")}
    for r in results:
        d = layout.shard_dir(r.split, r.magcode)
        names = sorted(p.name for p in d.iterdir() if p.name.startswith(f"{r.split}-{r.magcode}-b007-"))
        assert names == [f"{r.split}-{r.magcode}-b007-{i:04d}.tar" for i in range(len(r.shards))] and len(r.shards) >= 2
        meta = pd.read_parquet(layout.tiles_path(r.split, r.magcode, 7))
        assert list(meta.columns) == list(writer.TILE_META_COLUMNS) and len(meta) == r.n_tiles
        assert set(meta["split"]) == {r.split} and set(meta["magcode"]) == {r.magcode}
        # parquet の行の順 = シャードの中の順．読み戻したキー・バイト列と一致する
        got = []
        for name in names:
            got += [(name, k, v) for k, v in read_shard(d / name)]
        assert [(n, k) for n, k, _ in got] == list(zip(meta["shard"], meta["key"]))
        assert [len(v) for _, _, v in got] == meta["jpeg_bytes"].tolist()
        for _, k, v in got:
            assert blobs[k] == v
        # シャードの大きさは tar の大きさ（件数 × メンバー）と一致し，目標に近い
        for info in r.shards:
            assert (d / info.name).stat().st_size == info.bytes
    # ホールドアウトのスライドのタイルはホールドアウトにだけ
    hold = pd.read_parquet(layout.tiles_path("holdout", "m025", 7))
    assert set(hold["slide_id"]) == {s.slide_id for s in sources if s.split == "holdout"}
    assert set(hold["project"]) <= {"TCGA-ABC", "TCGA-DEF"} and hold["patient_id"].str.startswith("TCGA-AA-").all()


def test_tiles_of_all_slides_are_interleaved_in_every_shard(tmp_path):
    sources, _ = build_sources(tmp_path, n_slides=8, per_code=80, codes=("m050",), splits=("pretrain",))
    layout = layout_of(tmp_path)
    merge_batch(layout, 0, sources, ["m050"], target_bytes=10_000_000, salt="s", tile_size=64)
    meta = pd.read_parquet(layout.tiles_path("pretrain", "m050", 0))
    first = meta.head(40)["slide_id"]
    assert first.nunique() >= 6  # 先頭の 40 枚に 8 枚中ほとんどのスライドが混ざる
    runs = (meta["slide_id"] != meta["slide_id"].shift()).cumsum().value_counts()
    assert runs.max() <= 6  # 同じスライドが長く続かない


def sha_of_outputs(layout):
    h = hashlib.sha256()
    for p in sorted(layout.shards.rglob("*.tar")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    for p in sorted(layout.tiles.rglob("*.parquet")):
        h.update(p.name.encode())
        h.update(pd.read_parquet(p).to_csv(index=False).encode())
    return h.hexdigest()


def test_merge_is_deterministic_whatever_order_the_slides_were_processed(tmp_path):
    sources, _ = build_sources(tmp_path / "a")
    l1 = layout_of(tmp_path / "x")
    merge_batch(l1, 2, sources, ["m025", "m050"], target_bytes=30_000, salt="s", tile_size=64)
    # 一時出力を別の場所へ移し，スライドの並びも変えても，同じバイト列になる
    moved = tmp_path / "moved"
    os.rename(tmp_path / "a" / "tmp", moved)
    shuffled = [SlideSource(s.slide_id, s.slide_barcode, s.patient_id, s.project, s.split, moved / s.slide_id) for s in reversed(sources)]
    l2 = layout_of(tmp_path / "y")
    merge_batch(l2, 2, shuffled, ["m025", "m050"], target_bytes=30_000, salt="s", tile_size=64)
    assert sha_of_outputs(l1) == sha_of_outputs(l2)
    # 種が違えば並びが変わる
    l3 = layout_of(tmp_path / "z")
    merge_batch(l3, 2, shuffled, ["m025", "m050"], target_bytes=30_000, salt="other", tile_size=64)
    assert sha_of_outputs(l3) != sha_of_outputs(l1)


def test_redoing_a_batch_replaces_its_outputs_and_leaves_other_batches(tmp_path):
    sources, _ = build_sources(tmp_path)
    layout = layout_of(tmp_path)
    merge_batch(layout, 0, sources, ["m025"], target_bytes=20_000, salt="s", tile_size=64)
    merge_batch(layout, 1, sources, ["m025"], target_bytes=20_000, salt="s", tile_size=64)
    before = sha_of_outputs(layout)
    d = layout.shard_dir("pretrain", "m025")
    (d / "pretrain-m025-b000-0099.tar").write_bytes(b"stale")  # 前回の実行が残した余計なシャード
    (d / "pretrain-m025-b000-0000.tar.part").write_bytes(b"half")
    merge_batch(layout, 0, sources, ["m025"], target_bytes=20_000, salt="s", tile_size=64)
    assert sha_of_outputs(layout) == before
    assert not (d / "pretrain-m025-b000-0099.tar").exists() and not list(d.glob("*.part"))
    assert layout.tiles_path("pretrain", "m025", 1).exists()


def test_a_group_without_tiles_writes_nothing(tmp_path):
    sources, _ = build_sources(tmp_path, n_slides=2, codes=("m025",), splits=("pretrain",))
    layout = layout_of(tmp_path)
    results = merge_batch(layout, 0, sources, ["m025", "m100"], target_bytes=20_000, salt="s", tile_size=64)
    assert [(r.split, r.magcode) for r in results] == [("pretrain", "m025")]
    assert not layout.tiles_path("holdout", "m025", 0).exists() and not layout.shard_dir("pretrain", "m100").exists()


def test_a_damaged_source_stops_before_any_final_shard_is_left_for_it(tmp_path):
    sources, _ = build_sources(tmp_path, n_slides=2, per_code=30, codes=("m025",), splits=("pretrain",))
    layout = layout_of(tmp_path)
    os.truncate(sources[1].tmp_dir / "m025.tar", 3000)  # 一時 tar が壊れている
    with pytest.raises(OSError):
        write_group(layout, writer.gather_group(sources, "pretrain", "m025"), "pretrain", "m025", 0, target_bytes=10**9, salt="s", tile_size=64)
    d = layout.shard_dir("pretrain", "m025")
    assert not list(d.glob("*.tar")) and not list(d.glob("*.part")) and not layout.tiles_path("pretrain", "m025", 0).exists()


def test_shard_members_are_plain_ustar_with_fixed_metadata(tmp_path):
    import tarfile

    sources, _ = build_sources(tmp_path, n_slides=2, codes=("m025",), splits=("pretrain",))
    layout = layout_of(tmp_path)
    merge_batch(layout, 0, sources, ["m025"], target_bytes=10**9, salt="s", tile_size=64)
    path = layout.shard_dir("pretrain", "m025") / "pretrain-m025-b000-0000.tar"
    with tarfile.open(path) as tf:
        members = tf.getmembers()
    assert len(members) == sum(40 + i for i in range(2))
    assert all((m.mtime, m.uid, m.gid, m.mode) == (0, 0, 0, 0o644) and m.name.endswith(".jpg") and m.name.count(".") == 1 for m in members)
