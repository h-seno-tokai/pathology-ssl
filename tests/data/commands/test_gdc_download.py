import argparse
import hashlib
import json
import os

import pandas as pd
import pytest
import yaml

from pathssl.data.commands import gdc_download
from pathssl.data.core import config
from pathssl.data.core.layout import RunLayout, write_mark
from pathssl.data.slides.listing import pending_gdc_slides, read_slide_list
from tests.data.support.rangeserver import RangeServer


def make_args(tmp_path, api, **kw):
    cfg = config.deep_merge(
        yaml.safe_load(config.DEFAULT_CONFIG.read_text(encoding="utf-8")),
        {"gdc": {"api_url": api, "download": {"connections": 3, "chunk_bytes": 100_000, "tries": 2, "timeout_s": 10}}},
    )
    path = tmp_path / "recipe" / "tcga.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    ns = dict(work_dir=tmp_path / "work", config=[path], verbose=False, connections=None, slide_id=None, limit=None)
    ns.update(kw)
    return argparse.Namespace(**ns)


def slides_table(bodies):
    rows = []
    for sid, (body, source, included) in bodies.items():
        rows.append(
            {
                "slide_id": sid, "slide_barcode": f"TCGA-XX-0000-01Z-00-{sid}", "file_name": f"{sid}.svs", "file_size": len(body),
                "md5sum": hashlib.md5(body).hexdigest(), "source": source, "included": included,
            }
        )
    return pd.DataFrame(rows)


def test_downloads_only_included_gdc_slides_and_skips_finished_ones(tmp_path):
    bodies = {
        "g1": (os.urandom(250_000), "gdc", True),
        "g2": (os.urandom(120_000), "gdc", True),  # 処理済み（タイル化の印がある）
        "g3": (os.urandom(10_000), "gdc", False),  # 除外
        "i1": (os.urandom(10_000), "idc", True),  # IDC から取る
    }
    meta = tmp_path / "work" / "meta"
    meta.mkdir(parents=True)
    slides_table(bodies).to_parquet(meta / "slides.parquet")
    layout = RunLayout(base=tmp_path / "work", root=tmp_path / "work")
    write_mark(layout.slide_state("g2"), {"slide_id": "g2", "status": "tiled"})
    files = {f"/data/{sid}": b for sid, (b, _, _) in bodies.items()}
    with RangeServer(files) as srv:
        rc = gdc_download.main(make_args(tmp_path, srv.url("")))
        assert rc == 0
        assert srv.n_requests("/data/g1") > 1 and srv.n_requests("/data/g2") == 0
        assert srv.n_requests("/data/g3") == 0 and srv.n_requests("/data/i1") == 0
        # 2 度目は何もしない
        before = srv.n_requests()
        assert gdc_download.main(make_args(tmp_path, srv.url(""))) == 0
        assert srv.n_requests() == before
    assert layout.gdc_slide("g1", "g1.svs").read_bytes() == bodies["g1"][0]
    assert not (tmp_path / "work" / "gdc" / "g2").exists()


def test_a_network_failure_on_one_slide_does_not_abort_the_run_and_leaves_no_part_file(tmp_path):
    """チャンクの再試行を尽くした NetworkError が main まで漏れて，残りのスライドを取らずに止まっていた．"""
    bodies = {"g1": (os.urandom(5_000), "gdc", True), "g2": (os.urandom(5_000), "gdc", True)}
    meta = tmp_path / "work" / "meta"
    meta.mkdir(parents=True)
    slides_table(bodies).to_parquet(meta / "slides.parquet")
    with RangeServer({f"/data/{sid}": b for sid, (b, _, _) in bodies.items()}) as srv:
        srv.failures["/data/g1"] = 10**6  # g1 だけずっと 503
        assert gdc_download.main(make_args(tmp_path, srv.url(""))) == 1
    layout = RunLayout(base=tmp_path / "work", root=tmp_path / "work")
    assert not layout.gdc_slide("g1", "g1.svs").exists() and layout.gdc_slide("g2", "g2.svs").exists()
    assert not list((tmp_path / "work" / "gdc" / "g1").glob("*"))  # 書きかけ（.part）も残らない


def test_a_failed_download_returns_nonzero_and_does_not_block_the_next_slide(tmp_path):
    bodies = {"g1": (os.urandom(5_000), "gdc", True), "g2": (os.urandom(5_000), "gdc", True)}
    meta = tmp_path / "work" / "meta"
    meta.mkdir(parents=True)
    df = slides_table(bodies)
    df.loc[df.slide_id == "g1", "md5sum"] = "0" * 32  # md5 が合わない
    df.to_parquet(meta / "slides.parquet")
    with RangeServer({f"/data/{sid}": b for sid, (b, _, _) in bodies.items()}) as srv:
        assert gdc_download.main(make_args(tmp_path, srv.url(""))) == 1
    layout = RunLayout(base=tmp_path / "work", root=tmp_path / "work")
    assert not layout.gdc_slide("g1", "g1.svs").exists() and layout.gdc_slide("g2", "g2.svs").exists()


def test_with_no_target_slide_nothing_is_requested_and_the_exit_code_is_0(tmp_path):
    """既定の対象（included で取得元が gdc）が 0 枚のとき（通常はこの場合）は，何もせず 0 で終わる．"""
    bodies = {"i1": (os.urandom(5_000), "idc", True), "g1": (os.urandom(5_000), "gdc", False)}  # IDC から取る／除外されている
    meta = tmp_path / "work" / "meta"
    meta.mkdir(parents=True)
    table = slides_table(bodies)
    table.to_parquet(meta / "slides.parquet")
    layout = RunLayout(base=tmp_path / "work", root=tmp_path / "work")
    none = pending_gdc_slides(layout, table)
    assert none.empty and list(none.columns) == list(table.columns)
    with RangeServer({f"/data/{sid}": b for sid, (b, _, _) in bodies.items()}) as srv:
        assert gdc_download.main(make_args(tmp_path, srv.url(""))) == 0
        assert srv.n_requests() == 0
    assert not (tmp_path / "work" / "gdc").exists()


# --------------------------------------------------------------------------- --slides / --dest / --parallel-files / --passes


def _write_slides(tmp_path, bodies):
    meta = tmp_path / "work" / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    slides_table(bodies).to_parquet(meta / "slides.parquet")


def test_read_slide_list_takes_one_per_line_or_a_csv_column_and_skips_comments_and_duplicates(tmp_path):
    plain = tmp_path / "plain.txt"
    plain.write_text("# 注釈\nTCGA-AA-0001-01Z-00-DX1\n\n  TCGA-AA-0002-01Z-00-DX1  \nTCGA-AA-0001-01Z-00-DX1\n", encoding="utf-8")
    assert read_slide_list(plain) == ["TCGA-AA-0001-01Z-00-DX1", "TCGA-AA-0002-01Z-00-DX1"]
    both = tmp_path / "both.csv"  # slide_id と barcode の両方があれば slide_id を読む．BOM つきでもよい
    both.write_text("﻿barcode,slide_id,project\nB1,id1,P\nB2,id2,P\n", encoding="utf-8")
    assert read_slide_list(both) == ["id1", "id2"]
    only_barcode = tmp_path / "bc.csv"
    only_barcode.write_text("barcode,project\nB1,P\nB2,P\n", encoding="utf-8")
    assert read_slide_list(only_barcode) == ["B1", "B2"]
    headerless = tmp_path / "hl.csv"  # 見出しがなければ先頭の列
    headerless.write_text("B1,x\nB2,y\n", encoding="utf-8")
    assert read_slide_list(headerless) == ["B1", "B2"]
    empty = tmp_path / "empty.txt"
    empty.write_text("# だけ\n\n", encoding="utf-8")
    assert read_slide_list(empty) == []


def test_slides_file_takes_any_listed_slide_in_its_order_into_dest_and_writes_done_markers(tmp_path):
    """included・source・処理の印にかかわらず，一覧のスライドだけを一覧の順に取り，--dest の下に置いて印を書く（既定の gdc/ には置かない）．"""
    bodies = {
        "a": (os.urandom(250_000), "gdc", False),  # 除外されたスライドでも取る
        "b": (os.urandom(120_000), "idc", False),  # 取得元が idc でも，GDC から取る
        "c": (os.urandom(10_000), "gdc", True),  # 一覧にない
        "d": (os.urandom(10_000), "idc", False),  # 一覧にない
    }
    _write_slides(tmp_path, bodies)
    listing = tmp_path / "list.csv"
    listing.write_text("slide_id\nb\nTCGA-XX-0000-01Z-00-a\n", encoding="utf-8")  # 1 枚は slide_id，1 枚はバーコード
    dest = tmp_path / "dest"
    with RangeServer({f"/data/{sid}": b for sid, (b, _, _) in bodies.items()}) as srv:
        rc = gdc_download.main(make_args(tmp_path, srv.url(""), slides=listing, dest=dest, parallel_files=1))
        assert rc == 0
        first_seen = list(dict.fromkeys(p for p, _ in srv.requests))
        assert first_seen == ["/data/b", "/data/a"]  # 一覧の順
        assert srv.n_requests("/data/c") == 0 and srv.n_requests("/data/d") == 0
        before = srv.n_requests()
        assert gdc_download.main(make_args(tmp_path, srv.url(""), slides=listing, dest=dest)) == 0  # 2 度目は何も取らない
        assert srv.n_requests() == before
    for sid in ("a", "b"):
        assert (dest / sid / f"{sid}.svs").read_bytes() == bodies[sid][0]
        marker = json.loads((dest / sid / "DONE.json").read_text(encoding="utf-8"))
        assert marker["slide_id"] == sid and marker["bytes"] == len(bodies[sid][0]) and marker["md5"] == hashlib.md5(bodies[sid][0]).hexdigest()
        assert not list((dest / sid).glob("*.part"))
    assert not (dest / "c").exists() and not (tmp_path / "work" / "gdc").exists()


def test_parallel_files_split_the_connections_and_take_every_file(tmp_path):
    bodies = {f"s{i}": (os.urandom(150_000 + i * 1000), "gdc", False) for i in range(5)}
    _write_slides(tmp_path, bodies)
    listing = tmp_path / "list.txt"
    listing.write_text("\n".join(bodies) + "\n", encoding="utf-8")
    dest = tmp_path / "dest"
    with RangeServer({f"/data/{sid}": b for sid, (b, _, _) in bodies.items()}) as srv:
        assert gdc_download.main(make_args(tmp_path, srv.url(""), slides=listing, dest=dest, parallel_files=3, connections=6)) == 0
    for sid, (body, _, _) in bodies.items():
        assert (dest / sid / f"{sid}.svs").read_bytes() == body and (dest / sid / "DONE.json").is_file()
    progress = json.loads((tmp_path / "work" / "logs" / "gdc-download-progress.json").read_text(encoding="utf-8"))
    assert progress["done"] == 5 and progress["failed"] == 0 and progress["bytes_done"] == sum(len(b) for b, _, _ in bodies.values())


def test_an_unknown_slide_in_the_list_stops_before_any_request(tmp_path):
    bodies = {"a": (os.urandom(5_000), "gdc", False)}
    _write_slides(tmp_path, bodies)
    listing = tmp_path / "list.txt"
    listing.write_text("TCGA-XX-0000-01Z-00-a\nTCGA-NOPE\n", encoding="utf-8")
    with RangeServer({"/data/a": bodies["a"][0]}) as srv:
        with pytest.raises(SystemExit) as e:
            gdc_download.main(make_args(tmp_path, srv.url(""), slides=listing, dest=tmp_path / "dest"))
        assert "TCGA-NOPE" in str(e.value)
        assert srv.n_requests() == 0
    assert not (tmp_path / "dest").exists()


def test_failed_slides_are_retried_in_a_later_pass_and_a_persistent_failure_returns_1(tmp_path):
    bodies = {"g1": (os.urandom(250_000), "gdc", False), "g2": (os.urandom(5_000), "gdc", False)}
    _write_slides(tmp_path, bodies)
    listing = tmp_path / "list.txt"
    listing.write_text("g1\ng2\n", encoding="utf-8")
    dest = tmp_path / "dest"
    with RangeServer({f"/data/{sid}": b for sid, (b, _, _) in bodies.items()}) as srv:
        srv.failures["/data/g1"] = 6  # 最初の試行（3 チャンク × 2 回）はすべて 503，次の試行は通る
        assert gdc_download.main(make_args(tmp_path, srv.url(""), slides=listing, dest=dest, passes=2, pass_wait=0.0)) == 0
    assert (dest / "g1" / "g1.svs").read_bytes() == bodies["g1"][0] and (dest / "g1" / "DONE.json").is_file()
    assert not list((dest / "g1").glob("*.part"))
    dest2 = tmp_path / "dest2"
    with RangeServer({f"/data/{sid}": b for sid, (b, _, _) in bodies.items()}) as srv:
        srv.failures["/data/g1"] = 10**6
        assert gdc_download.main(make_args(tmp_path, srv.url(""), slides=listing, dest=dest2, passes=2, pass_wait=0.0)) == 1
    assert (dest2 / "g2" / "DONE.json").is_file() and not (dest2 / "g1" / "g1.svs").exists() and not (dest2 / "g1" / "DONE.json").exists()
    progress = json.loads((tmp_path / "work" / "logs" / "gdc-download-progress.json").read_text(encoding="utf-8"))
    assert progress["failed"] == 1 and progress["done"] == 2


def test_the_progress_does_not_count_the_bytes_of_a_file_that_is_fetched_again_after_a_failure(tmp_path, monkeypatch):
    """ファイルの途中で失敗して次の試行で最初から取り直したとき，進捗のバイト数が全体を超えていた（残り時間が 0 になった）．"""
    from pathssl.data.core import net

    monkeypatch.setattr(net, "_backoff", lambda *a, **k: 0.0)
    bodies = {"g1": (os.urandom(250_000), "gdc", False), "g2": (os.urandom(5_000), "gdc", False)}
    _write_slides(tmp_path, bodies)
    listing = tmp_path / "list.txt"
    listing.write_text("g1\ng2\n", encoding="utf-8")
    with RangeServer({f"/data/{sid}": b for sid, (b, _, _) in bodies.items()}) as srv:
        srv.fail_starts["/data/g1"] = {200_000: 2}  # 最後のチャンクだけ，最初の試行（2 回）は 503，次の試行は通る
        rc = gdc_download.main(make_args(tmp_path, srv.url(""), slides=listing, dest=tmp_path / "dest", passes=2, pass_wait=0.0, connections=1))
        assert rc == 0 and srv.n_requests("/data/g1") == 2 + 2 + 3  # 1 回目: 先頭の 2 チャンクと，失敗した最後のチャンクの 2 回，2 回目: 3 チャンク
    progress = json.loads((tmp_path / "work" / "logs" / "gdc-download-progress.json").read_text(encoding="utf-8"))
    total = sum(len(b) for b, _, _ in bodies.values())
    assert progress["done"] == 2 and progress["failed"] == 0 and progress["bytes_done"] == progress["bytes_total"] == total


def test_the_log_option_moves_the_log_and_the_progress_file(tmp_path):
    bodies = {"a": (os.urandom(5_000), "gdc", False)}
    _write_slides(tmp_path, bodies)
    listing = tmp_path / "list.txt"
    listing.write_text("a\n", encoding="utf-8")
    log = tmp_path / "elsewhere" / "other.log"
    with RangeServer({"/data/a": bodies["a"][0]}) as srv:
        assert gdc_download.main(make_args(tmp_path, srv.url(""), slides=listing, dest=tmp_path / "x", log=log)) == 0
    assert log.is_file() and (tmp_path / "elsewhere" / "other-progress.json").is_file()
    assert not (tmp_path / "work" / "logs" / "gdc-download.log").exists()
