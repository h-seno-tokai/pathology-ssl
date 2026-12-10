"""GrandQC マスクの取得・検証・展開・索引と masks サブコマンド．サーバーはローカルのループバックだけ（通信なし）．"""

import hashlib
import io
import json
import os
import shutil
import tarfile
import time

import pandas as pd
import pytest
from PIL import Image

from pathssl.data.core import net
from pathssl.data.masks import archive
from pathssl.data.masks.archive import RecordFile
from pathssl.data.slides import manifest, mask_sync
from tests.data.support.manifest_world import World, make_ws
from tests.data.support.rangeserver import RangeServer

CHUNK = 1000


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def payload(n=3500, seed=1) -> bytes:
    return bytes((i * 31 + seed) % 251 for i in range(n))


def record_file(server, name, data) -> RecordFile:
    return RecordFile(name, len(data), md5(data), server.url(f"/{name}"))


def quick_fetch(url, start, length):
    """再試行の待ちを短くした Range 取得（実際の取得と同じ ``net.range_get``）．"""
    return net.range_get(url, start, length, tries=3, timeout=5, base_wait=0.01, max_wait=0.05)


def make_tar(path, members: dict[str, bytes]):
    with tarfile.open(path, "w") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 1_700_000_000
            tf.addfile(info, io.BytesIO(data))
    return path


def png_bytes(size=(20, 10)) -> bytes:
    buf = io.BytesIO()
    Image.new("L", size).save(buf, "PNG")
    return buf.getvalue()


# --------------------------------------------------------------------------- レコード


RECORD = {
    "id": 123,
    "files": [
        {"key": "B.tar", "size": 20, "checksum": "md5:" + "b" * 32, "links": {"self": "https://example.test/api/records/123/files/B.tar/content"}},
        {"key": "A.tar", "size": 10, "checksum": "md5:" + "A" * 32},
        {"key": "README.txt", "size": 1, "checksum": "md5:" + "0" * 32},
    ],
}


def test_parse_record_sorts_and_keeps_only_tars():
    files = archive.parse_record(RECORD)
    assert [f.key for f in files] == ["A.tar", "B.tar"]
    assert files[0].md5 == "a" * 32 and files[0].url == "https://zenodo.org/api/records/123/files/A.tar/content"  # URL は組み立てる
    assert files[1].url.startswith("https://example.test/") and files[1].stem == "B"


def test_parse_record_requires_md5():
    bad = {"id": 1, "files": [{"key": "X.tar", "size": 1, "checksum": "sha1:abc"}]}
    with pytest.raises(ValueError):
        archive.parse_record(bad)


def test_fetch_record_uses_the_saved_copy(tmp_path, monkeypatch):
    cache = tmp_path / "rec.json"
    calls = []
    monkeypatch.setattr(net, "get_json", lambda url, **kw: calls.append(url) or RECORD)
    assert archive.fetch_record(123, cache, api="https://example.test/api") == RECORD
    assert calls == ["https://example.test/api/records/123"] and json.loads(cache.read_text()) == RECORD
    assert archive.fetch_record(123, cache) == RECORD and len(calls) == 1  # 2 回目は保存したものを使う
    archive.fetch_record(123, cache, refresh=True)
    assert len(calls) == 2


@pytest.mark.network
def test_live_record_lists_the_masks(tmp_path):
    record = archive.fetch_record(14041578, tmp_path / "rec.json")
    files = {f.key: f for f in archive.parse_record(record)}
    assert len(files) == 36 and {"BRCA.tar", "LUAD.tar", "RCC.tar", "TGCT_2.tar"} <= set(files)
    assert files["BRCA.tar"].size == 2098442240 and files["BRCA.tar"].md5 == "a9c2dc5a8d2c11baf32cd4f34420fae3"


@pytest.mark.network
def test_live_download_of_the_smallest_tar(tmp_path):
    """実際の Zenodo から最小の tar（約 28 MB）を 4 MiB ずつ Range 要求で取り，md5 を確かめて展開する（1 分ほどかかる）．"""
    record = archive.fetch_record(14041578, tmp_path / "rec.json")
    chol = next(f for f in archive.parse_record(record) if f.key == "CHOL.tar")
    assert chol.size < 30_000_000
    st = archive.sync_tars(tmp_path / "masks", [chol], connections=8, chunk=4 << 20)
    assert [s.state for s in st] == ["extracted"]
    pngs = list((tmp_path / "masks").rglob("*_mask.png"))
    assert len(pngs) == 39 and archive.md5_file(tmp_path / "masks" / "CHOL.tar") == chol.md5


# --------------------------------------------------------------------------- 取得


def test_download_tars_downloads_verifies_and_marks(tmp_path):
    a, b = payload(3500, 1), payload(2200, 2)
    with RangeServer({"/A.tar": a, "/B.tar": b}) as srv:
        files = [record_file(srv, "A.tar", a), record_file(srv, "B.tar", b)]
        errors = archive.download_tars(tmp_path, files, connections=4, chunk=CHUNK, fetch=quick_fetch)
        assert errors == {"A.tar": None, "B.tar": None}
        assert srv.n_requests("/A.tar") == 4 and srv.n_requests("/B.tar") == 3  # 範囲の数
    assert (tmp_path / "A.tar").read_bytes() == a and (tmp_path / "B.tar").read_bytes() == b
    assert (tmp_path / ".md5ok_A.tar").read_text().strip() == md5(a)
    # 作業用のファイルは残らない
    assert not [p for p in tmp_path.iterdir() if ".part" in p.name]


def test_download_retries_transient_errors(tmp_path):
    a = payload(2500)
    with RangeServer({"/A.tar": a}) as srv:
        srv.failures["/A.tar"] = 2  # 最初の 2 要求は 503
        errors = archive.download_tars(tmp_path, [record_file(srv, "A.tar", a)], connections=1, chunk=CHUNK, fetch=quick_fetch)
    assert errors == {"A.tar": None} and (tmp_path / "A.tar").read_bytes() == a


def test_download_resumes_from_the_recorded_ranges(tmp_path):
    a = payload(3500)
    with RangeServer({"/A.tar": a}) as srv:
        f = record_file(srv, "A.tar", a)

        def broken(url, start, length):
            if start == 2000:  # 3 番目の範囲だけ取れない
                raise net.NetworkError("down", url=url)
            return quick_fetch(url, start, length)

        errors = archive.download_tars(tmp_path, [f], connections=2, chunk=CHUNK, fetch=broken)
        assert errors["A.tar"] and "down" in errors["A.tar"]
        assert not (tmp_path / "A.tar").exists()
        side = json.loads((tmp_path / ".A.tar.part.json").read_text())
        assert side["done"] == [0, 1, 3] and (tmp_path / ".A.tar.part").stat().st_size == len(a)
        before = srv.n_requests()
        errors = archive.download_tars(tmp_path, [f], connections=2, chunk=CHUNK, fetch=quick_fetch)
        assert errors == {"A.tar": None}
        assert srv.n_requests() - before == 1  # 欠けた範囲だけ取った
    assert (tmp_path / "A.tar").read_bytes() == a and not (tmp_path / ".A.tar.part.json").exists()


def test_download_discards_a_file_whose_md5_does_not_match(tmp_path):
    a = payload(2500)
    with RangeServer({"/A.tar": a}) as srv:
        f = RecordFile("A.tar", len(a), "0" * 32, srv.url("/A.tar"))  # レコードの md5 と中身が違う
        errors = archive.download_tars(tmp_path, [f], connections=2, chunk=CHUNK, fetch=quick_fetch)
    assert "md5 mismatch" in errors["A.tar"]
    assert not (tmp_path / "A.tar").exists() and not (tmp_path / ".md5ok_A.tar").exists()
    assert not (tmp_path / ".A.tar.part").exists() and not (tmp_path / ".A.tar.part.json").exists()  # 最初からやり直せる


def test_download_rejects_a_server_that_ignores_range(tmp_path):
    a = payload(2500)
    with RangeServer({"/A.tar": a}, ignore_range=True) as srv:
        errors = archive.download_tars(tmp_path, [record_file(srv, "A.tar", a)], connections=1, chunk=CHUNK, fetch=quick_fetch)
    assert errors["A.tar"] and not (tmp_path / "A.tar").exists()


def test_download_discards_stale_progress_for_a_different_file(tmp_path):
    a = payload(2500)
    (tmp_path / ".A.tar.part").write_bytes(b"x" * 2500)
    (tmp_path / ".A.tar.part.json").write_text(json.dumps({"size": 2500, "chunk": CHUNK, "md5": "f" * 32, "done": [0, 1, 2]}))
    with RangeServer({"/A.tar": a}) as srv:
        errors = archive.download_tars(tmp_path, [record_file(srv, "A.tar", a)], connections=2, chunk=CHUNK, fetch=quick_fetch)
        assert errors == {"A.tar": None} and srv.n_requests() == 3  # 別のファイルの記録は引き継がない
    assert (tmp_path / "A.tar").read_bytes() == a


# --------------------------------------------------------------------------- 展開


def test_extract_tar_is_idempotent_and_repairs_partial_files(tmp_path):
    p1, p2 = png_bytes((20, 10)), png_bytes((30, 12))
    tar = make_tar(tmp_path / "A.tar", {"A/mask_qc/x.svs_mask.png": p1, "A/mask_qc/y.svs_mask.png": p2})
    dest = tmp_path / "out"
    marker = dest / ".extracted_A.tar"
    r = archive.extract_tar(tar, dest, marker=marker)
    assert (r.n_files, r.n_written, r.n_skipped) == (2, 2, 0) and marker.exists()
    x, y = dest / "A/mask_qc/x.svs_mask.png", dest / "A/mask_qc/y.svs_mask.png"
    assert x.read_bytes() == p1 and y.read_bytes() == p2
    ino = {p: p.stat().st_ino for p in (x, y)}
    r = archive.extract_tar(tar, dest, marker=marker)
    assert (r.n_written, r.n_skipped) == (0, 2) and {p: p.stat().st_ino for p in (x, y)} == ino  # 触らない
    # 途中で切れたファイルと欠けたファイルだけ書き直す
    x.write_bytes(p1[:-5])
    y.unlink()
    r = archive.extract_tar(tar, dest, marker=marker)
    assert (r.n_written, r.n_skipped) == (2, 0) and x.read_bytes() == p1 and y.read_bytes() == p2
    assert not [p for p in dest.rglob("*") if ".part" in p.name]


def test_extract_tar_refuses_unsafe_members(tmp_path):
    members = {
        "A/mask_qc/ok.svs_mask.png": b"1",
        "../evil.png": b"2",
        "/abs.png": b"3",
        "top.png": b"4",  # 置き場の直下には展開しない
        ".extracted_A.tar": b"5",  # 印を偽造させない
        "A/../../up.png": b"6",
        "A/.hidden/x.png": b"7",
    }
    tar = make_tar(tmp_path / "A.tar", members)
    dest = tmp_path / "out"
    r = archive.extract_tar(tar, dest)
    assert (r.n_files, r.n_written, r.n_ignored) == (1, 1, 6)
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_file() and p.name != "A.tar") == ["out/A/mask_qc/ok.svs_mask.png"]


# --------------------------------------------------------------------------- 状態の判定と同期


def test_classify_tar_states(tmp_path):
    data = payload(100)
    f = RecordFile("A.tar", len(data), md5(data), "http://x/A.tar")
    now = time.time()
    c = lambda **kw: archive.classify_tar(tmp_path, f, busy_s=120, now=now, **kw)  # noqa: E731
    assert c().state == "missing"
    tar = tmp_path / "A.tar"
    tar.write_bytes(data[:50])
    os.utime(tar, (now - 1000, now - 1000))
    assert c().state == "partial"
    tar.write_bytes(data)
    os.utime(tar, (now - 1000, now - 1000))
    assert c().state == "unverified"
    os.utime(tar, (now - 5, now - 5))
    assert c().state == "busy"  # 印がなく最近まで書かれている
    archive.md5ok_marker(tmp_path, "A.tar").write_text(md5(data) + "\n")
    assert c().state == "verified"  # 印があれば最近でもよい
    archive.md5ok_marker(tmp_path, "A.tar").write_text("0" * 32 + "\n")
    os.utime(tar, (now - 1000, now - 1000))
    assert c().state == "unverified"  # 印の md5 がレコードと違う
    archive.extracted_marker(tmp_path, "A.tar").write_text("")
    assert c().state == "extracted"
    assert c(verify=True).state == "unverified"  # 確かめ直すときは印を信じない
    tar.unlink()
    assert c().state == "extracted" and c(verify=True).state == "extracted"  # tar がなければ印を信じる


def test_sync_tars_downloads_verifies_extracts_and_is_idempotent(tmp_path):
    members_a = {"A/mask_qc/a1.svs_mask.png": png_bytes(), "A/mask_qc/a2.svs_mask.png": png_bytes((9, 9))}
    members_b = {"B/mask_qc/b1.svs_mask.png": png_bytes((7, 5))}
    src = tmp_path / "src"
    src.mkdir()
    ta, tb = make_tar(src / "A.tar", members_a), make_tar(src / "B.tar", members_b)
    work = tmp_path / "masks"
    with RangeServer({"/A.tar": ta.read_bytes(), "/B.tar": tb.read_bytes(), "/C.tar": b"junk"}) as srv:
        files = [record_file(srv, "A.tar", ta.read_bytes()), record_file(srv, "B.tar", tb.read_bytes())]
        # B は手元にあり印がない（md5 を計算する）．C は取得できない．
        work.mkdir()
        shutil.copy(tb, work / "B.tar")
        os.utime(work / "B.tar", (time.time() - 1000,) * 2)
        files.append(RecordFile("C.tar", 4, "0" * 32, srv.url("/C.tar")))
        st = archive.sync_tars(work, files, connections=2, chunk=1024, tries=2, fetch=quick_fetch, busy_s=120)
        by = {s.name: s for s in st}
        assert by["A.tar"].state == "extracted" and by["B.tar"].state == "extracted" and by["C.tar"].state == "failed"
        n = srv.n_requests()
        assert (work / "A/mask_qc/a2.svs_mask.png").read_bytes() == members_a["A/mask_qc/a2.svs_mask.png"]
        assert (work / "B/mask_qc/b1.svs_mask.png").exists() and (work / ".extracted_A.tar").exists() and (work / ".md5ok_B.tar").exists()
        # 2 回目: A と B は何もしない
        st2 = archive.sync_tars(work, files, connections=2, chunk=1024, tries=2, fetch=quick_fetch, busy_s=120)
        assert {s.name: s.state for s in st2}["A.tar"] == "extracted"
        assert srv.n_requests() - n <= 1  # C だけ再取得を試みる（範囲 1 つ）


def test_sync_tars_leaves_a_recently_written_tar_alone(tmp_path):
    """別のプロセスが取得中かもしれない tar（印がなく最近まで書かれている）は触らず，取得もしない．"""
    data = make_tar(tmp_path / "A.tar", {"A/mask_qc/a.svs_mask.png": png_bytes()}).read_bytes()
    with RangeServer({"/A.tar": data}) as srv:
        f = record_file(srv, "A.tar", data)
        (tmp_path / "A.tar").write_bytes(data[:100] + bytes(len(data) - 100))  # 大きさは同じで中身はまだ書きかけ
        st = archive.sync_tars(tmp_path, [f], fetch=quick_fetch, busy_s=120)
        assert st[0].state == "busy" and srv.n_requests() == 0
        assert not (tmp_path / "A").exists() and not archive.md5ok_marker(tmp_path, "A.tar").exists()
        # しばらく書かれていなければ，md5 が合わないので取り直す
        os.utime(tmp_path / "A.tar", (time.time() - 1000,) * 2)
        st = archive.sync_tars(tmp_path, [f], connections=1, chunk=1 << 20, fetch=quick_fetch, busy_s=120)
        assert st[0].state == "extracted" and (tmp_path / "A/mask_qc/a.svs_mask.png").exists()


def test_masks_lock_is_exclusive(tmp_path):
    with archive.masks_lock(tmp_path):
        with pytest.raises(archive.LockedError), archive.masks_lock(tmp_path):
            pass
    with archive.masks_lock(tmp_path):  # 解放後は取れる
        pass


# --------------------------------------------------------------------------- 索引


def test_index_frame(tmp_path):
    from pathssl.data.masks import match

    d = tmp_path / "A" / "mask_qc"
    d.mkdir(parents=True)
    Image.new("L", (30, 20)).save(d / "TCGA-3C-AALI-01Z-00-DX1.F6E9A5DF-D8FB-45CF-B4BD-C6B76294C291.svs_mask.png")
    Image.new("L", (11, 7)).save(d / "TCGA-XF-A9SJ (1).svs_mask.png")
    df = archive.index_frame(match.scan_masks(tmp_path))
    assert list(df.columns) == archive.INDEX_COLUMNS and len(df) == 2
    a = df.set_index("svs_name").loc["TCGA-3C-AALI-01Z-00-DX1.F6E9A5DF-D8FB-45CF-B4BD-C6B76294C291.svs"]
    assert a["rel"].startswith("A/mask_qc/") and a["barcode"] == "tcga-3c-aali-01z-00-dx1" and pd.isna(a["patient_id"])
    assert (a["width"], a["height"], bool(a["usable"])) == (30, 20, True) and a["bytes"] > 0
    b = df.set_index("svs_name").loc["TCGA-XF-A9SJ (1).svs"]
    assert b["patient_id"] == "tcga-xf-a9sj" and pd.isna(b["barcode"])


# --------------------------------------------------------------------------- masks サブコマンド


def test_run_masks_restores_the_manifest_from_a_server(tmp_path):
    """マスクの置き場を空にして，Zenodo の代わりのローカルサーバーから取り直すと，マニフェストの除外が元に戻る．"""
    world = World(tmp_path)
    ws = make_ws(world)
    src, _ = world.sources()
    before = manifest.build_manifest(ws, sources=src)
    assert before["mask_status"].eq("ok").sum() > 40

    tar_path = tmp_path / "srv" / "AA.tar"
    tar_path.parent.mkdir()
    with tarfile.open(tar_path, "w") as tf:
        tf.add(world.masks / "AA", arcname="AA")
    data = tar_path.read_bytes()
    shutil.rmtree(world.masks)
    emptied = manifest.refresh_masks(ws, quiet=True)
    assert emptied["mask_status"].eq("ok").sum() == 0 and (emptied["exclude_reason"] == "no_mask").sum() > 40

    with RangeServer({"/AA.tar": data}) as srv:
        record = {"id": 7, "files": [{"key": "AA.tar", "size": len(data), "checksum": "md5:" + md5(data), "links": {"self": srv.url("/AA.tar")}}]}
        (ws.meta).mkdir(parents=True, exist_ok=True)
        (ws.meta / "zenodo_record.json").write_text(json.dumps(record))
        result = mask_sync.run_masks(ws, fetch=quick_fetch)
        assert result.ok and [s.state for s in result.statuses] == ["extracted"]
        assert srv.n_requests() >= 1
        n = srv.n_requests()

        after = pd.read_parquet(ws.slides_parquet)
        assert before.set_index("slide_id")["exclude_reason"].sort_index().equals(after.set_index("slide_id")["exclude_reason"].sort_index())
        assert (after["mask_status"] == "ok").sum() == (before["mask_status"] == "ok").sum()
        idx = pd.read_parquet(ws.meta / "masks_index.parquet")
        assert len(idx) == result.index.n_files > 40 and idx["usable"].all()
        assert (ws.masks_dir / ".extracted_AA.tar").exists() and (ws.masks_dir / ".md5ok_AA.tar").exists()
        summary = (ws.meta / "masks_summary.txt").read_text()
        for needle in ("tar: extracted 1", "TCGA-AA", "TCGA-BB", "coverage", "exact", "patient"):
            assert needle in summary
        assert "1.5 が" in summary and "1 が" in summary  # マスクの MPP（1.5 と 1.0）ごとのスライド数

        # 再実行は何も取らず，結果も変わらない
        again = mask_sync.run_masks(ws, fetch=quick_fetch)
        assert again.ok and srv.n_requests() == n


def test_run_masks_without_the_record_indexes_what_exists(tmp_path, monkeypatch):
    world = World(tmp_path)
    ws = make_ws(world)
    src, _ = world.sources()
    manifest.build_manifest(ws, sources=src)

    def down(*a, **k):
        raise net.NetworkError("offline")

    monkeypatch.setattr(net, "get_json", down)  # 保存したレコードがなく，取得もできない
    result = mask_sync.run_masks(ws)
    assert not result.ok and "Zenodo のレコードを取れない" in result.problems[0]
    assert result.index.n_files > 40 and result.slides is not None and (ws.meta / "masks_index.parquet").exists()


def test_formula_exact_marks_masks_that_match_the_patch_grid_size():
    from pathssl.data.masks import geometry

    def row(w, h, mpp, mm, dw=0, dh=0, status="ok", has_mpp=True, how="exact"):
        return {
            "width": w, "height": h, "mpp": mpp, "mask_mpp": mm, "has_mpp": has_mpp, "mask_status": status, "mask_match": how,
            "mask_width": geometry.canvas_size(w, mpp, mm) + dw, "mask_height": geometry.canvas_size(h, mpp, mm) + dh,
        }

    df = pd.DataFrame(
        [
            row(84003, 41628, 0.5015, 1.0),  # 1.0 µm/px
            row(93991, 44517, 0.5023, 1.5),  # 1.5 µm/px
            row(93991, 44517, 0.5023, 1.5, dw=1),  # 1 px 違う
            row(40000, 30000, 0.25, 1.5, status="missing"),  # 照合できていない
            row(40000, 30000, 0.25, 1.5, has_mpp=False),  # MPP がない
        ]
    )
    df["mask_width"] = df["mask_width"].astype("Int64")
    got = mask_sync.formula_exact(df)
    assert got.tolist()[:3] == [True, True, False] and got.isna().tolist()[3:] == [True, True]
    assert got.dtype == "boolean"


def test_main_returns_nonzero_while_incomplete(tmp_path, capsys):
    from pathssl.data import __main__ as entry

    world = World(tmp_path)
    ws = make_ws(world)
    src, _ = world.sources()
    manifest.build_manifest(ws, sources=src)
    data = png_bytes()
    record = {"id": 7, "files": [{"key": "Z.tar", "size": len(data), "checksum": "md5:" + md5(data), "links": {"self": "http://127.0.0.1:9/Z.tar"}}]}
    (ws.meta / "zenodo_record.json").write_text(json.dumps(record))
    argv = ["masks", "--work-dir", str(ws.root), "--masks-dir", str(world.masks), "--no-download", "--no-refresh"]
    assert entry.main(argv) == 1  # Z.tar は手元にない
    out = capsys.readouterr().out
    assert "Z.tar: missing" in out and "置き場にある PNG" in out
    assert entry.main([*argv, "--only", "Q"]) == 2  # レコードにない tar: 理由はログ（標準エラー）に出て，終了コードは 2
    assert "レコードにない tar" in capsys.readouterr().err


def test_main_refuses_to_run_twice_on_the_same_masks_dir(tmp_path, capsys):
    from pathssl.data import __main__ as entry

    world = World(tmp_path)
    ws = make_ws(world)
    src, _ = world.sources()
    manifest.build_manifest(ws, sources=src)
    argv = ["masks", "--work-dir", str(ws.root), "--masks-dir", str(world.masks), "--no-download", "--no-refresh"]
    with archive.masks_lock(world.masks):
        assert entry.main(argv) == 3  # 別の masks が使っている
    assert "別の masks" in capsys.readouterr().err
