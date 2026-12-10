import argparse
import hashlib
import json
import os

import pandas as pd
import pytest
import yaml

from pathssl.data.commands import idc_download
from pathssl.data.core import config
from tests.data.support.gcs_server import GcsLikeServer


def make_args(tmp_path, **kw):
    cfg = config.deep_merge(
        yaml.safe_load(config.DEFAULT_CONFIG.read_text(encoding="utf-8")),
        {"download": {"tries": 2, "timeout_s": 10, "chunk_bytes": 8192, "slide_passes": 1, "pass_wait_s": [0], "guard_poll_s": 0.05},
         "batching": {"min_free_bytes": 1}, "idc": {"streams": 3}},
    )
    path = tmp_path / "recipe" / "tcga.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    ns = dict(work_dir=tmp_path / "work", config=[path], verbose=False, slides=tmp_path / "list.txt", dest=tmp_path / "dest", streams=None, limit=None)
    ns.update(kw)
    return argparse.Namespace(**ns)


def make_world(tmp_path, srv, slide_files):
    """``slide_files``: {slide_id: [本体, ...]}．最初の本体以外は VOLUME，``thumb`` は ``download`` が偽のサムネイル．"""
    meta = tmp_path / "work" / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    slides, rows, paths = [], [], {}
    for sid, bodies in slide_files.items():
        slides.append({"slide_id": sid, "slide_barcode": f"TCGA-XX-0000-01Z-00-{sid}", "source": "idc", "included": False})
        for k, body in enumerate(bodies):
            uuid = f"{sid}-inst{k}"
            path = f"/bucket/{sid}/{uuid}.dcm"
            paths[path] = body
            rows.append({"slide_id": sid, "series_uid": f"series-{sid}", "sop_instance_uid": f"sop-{sid}-{k}", "instance_uuid": uuid,
                         "instance_size": len(body), "kind": "volume", "width": 1000 >> k, "height": 800 >> k, "pixel_spacing_um": 0.25 * (1 << k),
                         "transfer_syntax": "1.2.840.10008.1.2.4.50", "download": True, "url": srv.url(path)})
        thumb = f"/bucket/{sid}/{sid}-thumb.dcm"
        paths[thumb] = b"thumb"
        rows.append({"slide_id": sid, "series_uid": f"series-{sid}", "sop_instance_uid": f"sop-{sid}-t", "instance_uuid": f"{sid}-thumb",
                     "instance_size": 5, "kind": "thumbnail", "width": 10, "height": 8, "pixel_spacing_um": 20.0,
                     "transfer_syntax": "1.2.840.10008.1.2.1", "download": False, "url": srv.url(thumb)})
    pd.DataFrame(slides).to_parquet(meta / "slides.parquet")
    pd.DataFrame(rows).to_parquet(meta / "idc_instances.parquet")
    srv.files.update(paths)
    return paths


def test_downloads_the_volume_instances_of_listed_slides_into_one_directory_per_slide_and_writes_done_markers(tmp_path):
    bodies = {"a": [os.urandom(30_000), os.urandom(9_000)], "b": [os.urandom(20_000)], "c": [os.urandom(5_000)]}
    with GcsLikeServer({}) as srv:
        make_world(tmp_path, srv, bodies)
        (tmp_path / "list.txt").write_text("b\nTCGA-XX-0000-01Z-00-a\n", encoding="utf-8")  # c は一覧にない
        assert idc_download.main(make_args(tmp_path)) == 0
        before = len(srv.requests)
        assert idc_download.main(make_args(tmp_path)) == 0  # 2 度目は何も取らない
        assert len(srv.requests) == before
        assert not any("thumb" in p or "/c/" in p or "-instc" in p for p in srv.requests)
    dest = tmp_path / "dest"
    assert sorted(p.name for p in dest.iterdir()) == ["a", "b"]
    for sid, files in bodies.items():
        if sid == "c":
            continue
        got = sorted(p.name for p in (dest / sid).glob("*.dcm"))
        assert got == sorted(f"{sid}-inst{k}.dcm" for k in range(len(files)))
        for k, body in enumerate(files):
            assert (dest / sid / f"{sid}-inst{k}.dcm").read_bytes() == body
        marker = json.loads((dest / sid / "DONE.json").read_text(encoding="utf-8"))
        assert marker["slide_id"] == sid and marker["files"] == len(files) and marker["bytes"] == sum(map(len, files))
        assert not list((dest / sid).glob("*.part"))
    progress = json.loads((tmp_path / "work" / "logs" / "idc-download-progress.json").read_text(encoding="utf-8"))
    assert progress["done"] == 2 and progress["failed"] == 0


def test_a_bad_md5_fails_the_slide_without_stopping_the_rest_and_leaves_no_file(tmp_path):
    bodies = {"a": [os.urandom(20_000)], "b": [os.urandom(10_000)]}
    with GcsLikeServer({}, bad_hash={"/bucket/a/a-inst0.dcm"}) as srv:
        make_world(tmp_path, srv, bodies)
        (tmp_path / "list.txt").write_text("a\nb\n", encoding="utf-8")
        assert idc_download.main(make_args(tmp_path)) == 1
    dest = tmp_path / "dest"
    assert not (dest / "a" / "a-inst0.dcm").exists() and not (dest / "a" / "DONE.json").exists() and not list((dest / "a").glob("*.part"))
    assert (dest / "b" / "DONE.json").is_file()
    progress = json.loads((tmp_path / "work" / "logs" / "idc-download-progress.json").read_text(encoding="utf-8"))
    assert progress["failed"] == 1 and progress["done"] == 2


def test_a_transient_failure_is_retried_in_a_later_pass(tmp_path):
    bodies = {"a": [os.urandom(20_000)]}
    with GcsLikeServer({}) as srv:
        make_world(tmp_path, srv, bodies)
        srv.fail["/bucket/a/a-inst0.dcm"] = 2  # 最初の試行（2 回）は 503，次の試行は通る
        (tmp_path / "list.txt").write_text("a\n", encoding="utf-8")
        assert idc_download.main(make_args(tmp_path)) == 0
    assert (tmp_path / "dest" / "a" / "a-inst0.dcm").read_bytes() == bodies["a"][0]
    assert (tmp_path / "dest" / "a" / "DONE.json").is_file()


def test_a_slide_without_instances_is_a_failure_and_a_missing_slide_stops_early(tmp_path):
    bodies = {"a": [os.urandom(5_000)]}
    with GcsLikeServer({}) as srv:
        make_world(tmp_path, srv, bodies)
        # 取るインスタンスが 1 つもないスライド
        slides = pd.read_parquet(tmp_path / "work" / "meta" / "slides.parquet")
        slides = pd.concat([slides, pd.DataFrame([{"slide_id": "z", "slide_barcode": "TCGA-XX-0000-01Z-00-z", "source": "idc", "included": False}])])
        slides.to_parquet(tmp_path / "work" / "meta" / "slides.parquet")
        (tmp_path / "list.txt").write_text("a\nz\n", encoding="utf-8")
        assert idc_download.main(make_args(tmp_path)) == 1
        assert (tmp_path / "dest" / "a" / "DONE.json").is_file() and not (tmp_path / "dest" / "z").exists()
        (tmp_path / "list.txt").write_text("a\nTCGA-NOPE\n", encoding="utf-8")
        n = len(srv.requests)
        with pytest.raises(SystemExit) as e:
            idc_download.main(make_args(tmp_path, dest=tmp_path / "dest2"))
        assert "TCGA-NOPE" in str(e.value) and len(srv.requests) == n


def test_a_complete_directory_without_a_marker_is_marked_without_new_requests_and_stale_parts_are_removed(tmp_path):
    bodies = {"a": [os.urandom(7_000)]}
    with GcsLikeServer({}) as srv:
        make_world(tmp_path, srv, bodies)
        d = tmp_path / "dest" / "a"
        d.mkdir(parents=True)
        (d / "a-inst0.dcm").write_bytes(bodies["a"][0])
        (d / "x.dcm.part").write_bytes(b"half")
        (tmp_path / "list.txt").write_text("a\n", encoding="utf-8")
        assert idc_download.main(make_args(tmp_path)) == 0
        assert srv.requests == []
    assert (d / "DONE.json").is_file() and not (d / "x.dcm.part").exists()
    assert hashlib.md5((d / "a-inst0.dcm").read_bytes()).hexdigest() == hashlib.md5(bodies["a"][0]).hexdigest()
