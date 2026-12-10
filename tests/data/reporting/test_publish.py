import shutil

import pytest

from pathssl.data.commands import publish as publish_command
from pathssl.data.core.layout import RunLayout
from pathssl.data.reporting import publish, report
from pathssl.data.reporting.publish import Item


@pytest.fixture(scope="module")
def reported(full_run):
    world, _ = full_run
    report.build_report(world.ws, RunLayout.from_workspace(world.ws), "pub")
    return world


def rel_files(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def test_publish_copies_only_the_small_metadata(reported, tmp_path):
    world = reported
    (world.ws.meta / "manifest.json").write_text('{"gdc_data_release": "x"}')  # 合成データにはないので足す
    dest = tmp_path / "out"
    assert publish_command.main(world.args(publish_dir=dest, report=["pub"], max_file_mb=200.0, dry_run=False, pilot=False)) == 0
    files = rel_files(dest)
    assert {"slides.parquet", "caps.json", "plan_summary.parquet", "plan_summary.txt", "manifest.json"} <= set(files)
    assert any(f.startswith("tiles/pretrain/m050/b") and f.endswith(".parquet") for f in files)
    assert "reports/pub/report.md" in files and "reports/pub/qc_grid_m050.jpg" in files
    # シャード・生データ・一時・状態・マスクの値などは決して入らない
    for f in files:
        assert not f.startswith(("shards/", "raw/", "work/", "state/", "qc/", "plan/", "meta/"))
        assert not f.endswith((".tar", ".dcm", ".svs", ".npz", ".part"))
    # 公開先には，データの出典とライセンスを書いた NOTICE.md を置く
    notice = (dest / "NOTICE.md").read_text(encoding="utf-8")
    assert "NOTICE.md" in files and notice == publish.NOTICE_TEXT
    for fact in ("CC BY 3.0", "CC BY-NC-SA 4.0", "doi:10.5281/zenodo.14041578", "doi:10.1038/s41467-024-54769-y", "Nature Communications 15, 10685 (2024)",
                 "overlay_*.jpg", "tissue_frac", "mask_*"):
        assert fact in notice, fact
    # 2 度目は何もコピーしない
    before = {f: (dest / f).stat().st_mtime_ns for f in files}
    assert publish_command.main(world.args(publish_dir=dest, report=["pub"], max_file_mb=200.0, dry_run=False, pilot=False)) == 0
    assert {f: (dest / f).stat().st_mtime_ns for f in rel_files(dest)} == before


def test_dry_run_lists_without_copying(reported, tmp_path, capsys):
    dest = tmp_path / "out"
    assert publish_command.main(reported.args(publish_dir=dest, report=["pub"], max_file_mb=200.0, dry_run=True, pilot=False)) == 0
    out = capsys.readouterr().out
    assert "slides.parquet" in out and "NOTICE.md" in out and "コピーはしていない" in out and not dest.exists()


def test_a_destination_inside_the_shards_or_raw_directory_is_refused(reported):
    root = reported.ws.root
    for sub in ("shards/pretrain", "raw", "state", "plan"):
        with pytest.raises(SystemExit, match="公開しない"):
            publish.check_destination(root / sub / "x", [root])
    publish.check_destination(root.parent / "elsewhere", [root])  # 外なら通る


def test_forbidden_suffixes_and_oversized_files_are_skipped(tmp_path):
    small, big, tar = tmp_path / "a.parquet", tmp_path / "b.parquet", tmp_path / "c.tar"
    small.write_bytes(b"x" * 10)
    big.write_bytes(b"x" * 5000)
    tar.write_bytes(b"x")
    ok, skipped = publish.filter_items([Item(small, "a"), Item(big, "b"), Item(tar, "c")], max_bytes=1000)
    assert [i.rel for i in ok] == ["a"]
    reasons = {i.rel: why for i, why in skipped}
    assert "大きすぎる" in reasons["b"] and "拡張子" in reasons["c"]


def test_publish_needs_a_destination_and_something_to_copy(reported, pristine, tmp_path):
    ns = reported.args(publish_dir=None, report=None, max_file_mb=200.0, dry_run=False, pilot=False)
    assert publish_command.main(ns) == 2  # 公開先なし（レシピにも paths.publish_dir はない）
    from tests.data.support.pipeline_fixtures import clone_world

    empty = clone_world(pristine, tmp_path / "e", {})
    (empty.ws.root / "plan" / "caps.json").unlink()
    (empty.ws.root / "plan" / "summary.parquet").unlink()
    (empty.ws.root / "plan" / "summary.txt").unlink()
    (empty.ws.root / "meta" / "manifest.json").unlink(missing_ok=True)
    empty.ws.slides_parquet.unlink()
    assert publish_command.main(empty.args(publish_dir=tmp_path / "o", report=None, max_file_mb=200.0, dry_run=False, pilot=False)) == 2


def test_files_that_mention_a_local_path_are_found_and_nothing_is_copied(reported, tmp_path):
    import pandas as pd

    world = reported
    work, masks = str(world.ws.root), str(world.ws.masks_dir)
    files = tmp_path / "files"
    files.mkdir()
    (files / "clean.md").write_text("no path", encoding="utf-8")
    (files / "leak.md").write_text(f"error at {work}/raw", encoding="utf-8")
    pd.DataFrame({"a": ["x", "y"], "n": [1, 2]}).to_parquet(files / "clean.parquet")
    pd.DataFrame({"a": ["x", f"{masks}/BRCA/a.png"], "n": [1, 2]}).to_parquet(files / "leak.parquet")
    (files / "image.png").write_bytes(work.encode())  # 画像は調べない
    items = [Item(files / n, n) for n in ("clean.md", "leak.md", "clean.parquet", "leak.parquet", "image.png")]
    assert [(it.rel, needle) for it, needle in publish.find_path_leaks(items, [work, masks])] == [("leak.md", work), ("leak.parquet", masks)]
    # 公開先には，何もコピーしない（一覧だけの --dry-run でも先に知らせる）
    layout = RunLayout.from_workspace(world.ws)
    report.build_report(world.ws, layout, "leaky")
    note = layout.reports / "leaky" / "note.md"
    note.write_text(f"see {work}/state", encoding="utf-8")
    dest = tmp_path / "out"
    try:
        assert publish_command.main(world.args(publish_dir=dest, report=["leaky"], max_file_mb=200.0, dry_run=False, pilot=False)) == 2
        assert not dest.exists()
        assert publish_command.main(world.args(publish_dir=dest, report=["leaky"], max_file_mb=200.0, dry_run=True, pilot=False)) == 2
    finally:
        shutil.rmtree(layout.reports / "leaky", ignore_errors=True)
