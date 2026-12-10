import io
import json

import pandas as pd
import pytest
from PIL import Image

from pathssl.data.commands import report as report_command, run
from pathssl.data.core.layout import RunLayout
from pathssl.data.pipeline import batches
from pathssl.data.reporting import images, report
from tests.data.support.pipeline_fixtures import BATCH2, build_dataset, clone_world, make_config


def test_report_on_a_finished_run(full_run):
    world, _ = full_run
    layout = RunLayout.from_workspace(world.ws)
    summary = report.build_report(world.ws, layout, "t1", workers=4)
    out = layout.reports / "t1"
    for f in ("report.md", "report.json", "counts.csv", "exclusions.csv"):
        assert (out / f).is_file()
    text = (out / "report.md").read_text(encoding="utf-8")
    for heading in ("## 件数", "## タイルの大きさ", "## シャード", "## 速度", "## 除外・失敗", "## マスクの位置合わせ", "## QC 画像"):
        assert heading in text
    # 件数: 選んだ枚数と書いた枚数が一致する（除外なし）．m025 は 0.5 µm のスライドには作れない
    counts = pd.read_csv(out / "counts.csv")
    assert list(counts.columns) == ["split", "magcode", "project", "planned", "written"]
    assert (counts["planned"] == counts["written"]).all() and counts.query("magcode == 'm025'")["written"].sum() == 0
    assert counts.query("magcode == 'm050' and split == 'pretrain'")["written"].sum() == 40
    assert summary["slides"] == {"tiled": 6} and summary["tiles"] == counts["written"].sum()
    # バイト・シャード・速度
    by_code = {r["magcode"]: r for r in summary["tile_bytes"]}
    assert by_code["m050"]["tiles"] == 60 and by_code["m050"]["mean"] > 1000 and by_code["m025"]["tiles"] == 0
    assert sum(r["shards"] for r in summary["shards"]) >= 6 and all(r["min"] <= r["median"] <= r["max"] for r in summary["shards"])
    tp = summary["throughput"]
    assert tp["tiled_slides"] == 6 and tp["tiles"] == summary["tiles"] and tp["download_mb_per_s"] > 0 and tp["tiles_per_s_per_worker"] > 0
    assert summary["estimate"] is None  # 試運転ではない
    assert summary["alignment"]["n"] == 6 and summary["alignment"]["min"] > 0.9 and summary["colors"] == {"SVS": 6}
    assert summary["alignment"]["tiled_below_sat_min"] == 0 and "align_iou_sat" in text
    assert summary["alignment"]["rules"] == {"iou": 6} and summary["alignment"]["recall_rule"]["below_and_passing"] == 0
    assert "位置合わせを通した規則" in text and "iou 6" in text and "recall が 0.95 以上" in text
    # QC 画像: 倍率ごとの格子（タイルのない倍率は作らない）と，3 枚の重ね合わせ
    assert sorted(f for f in summary["images"] if f.startswith("qc_grid")) == ["qc_grid_m050.jpg", "qc_grid_m100.jpg", "qc_grid_m200.jpg"]
    overlays = [f for f in summary["images"] if f.startswith("overlay_")]
    assert len(overlays) == 3
    grid = Image.open(out / "qc_grid_m050.jpg")
    tile_px, gap = 192, 4
    assert grid.size == (8 * tile_px + 9 * gap,) * 2
    cell = grid.crop((gap, gap, gap + tile_px, gap + tile_px))
    assert cell.convert("L").getextrema()[1] - cell.convert("L").getextrema()[0] > 10  # 空白ではない
    ov = Image.open(out / overlays[0])
    assert ov.size[0] > 2 * 100 and ov.size[1] > 100  # サムネイル 2 枚を並べた図


def test_the_grid_shows_tiles_from_the_shards_and_is_reproducible(full_run):
    world, _ = full_run
    layout = RunLayout.from_workspace(world.ws)
    tiles = report.load_tiles(layout)
    a = images.qc_grid(layout, tiles, "m100", grid=3, tile_px=64, salt="s")
    b = images.qc_grid(layout, tiles, "m100", grid=3, tile_px=64, salt="s")
    c = images.qc_grid(layout, tiles, "m100", grid=3, tile_px=64, salt="other")
    assert a.tobytes() == b.tobytes() and a.tobytes() != c.tobytes()
    assert images.qc_grid(layout, tiles, "m025", grid=3, tile_px=64, salt="s") is None
    # 取り出した JPEG は，tiles.parquet のバイト数と合う
    rows = tiles[tiles["magcode"] == "m050"].head(5)
    data = images.read_jpegs(layout, rows)
    assert [len(data[k]) for k in rows["key"]] == rows["jpeg_bytes"].tolist()
    assert all(Image.open(io.BytesIO(v)).size == (392, 392) for v in data.values())


def test_overlay_slides_are_picked_deterministically_from_different_projects(full_run):
    world, _ = full_run
    slides = pd.read_parquet(RunLayout.from_workspace(world.ws).slides_parquet)
    a = [s["slide_id"] for s in images.pick_overlay_slides(slides, 2, "s")]
    assert a == [s["slide_id"] for s in images.pick_overlay_slides(slides, 2, "s")]
    assert len({slides.set_index("slide_id").loc[i, "project"] for i in a}) == 2
    assert len(images.pick_overlay_slides(slides, 10, "s")) == 6  # あるだけ


def test_report_cli_and_pilot_estimate(pristine, tmp_path):
    world = clone_world(pristine, tmp_path, BATCH2)
    assert run.main(world.args(pilot=3)) == 0
    ns = world.args(name="pilot-check")
    ns.pilot = True
    ns.workers = 24
    assert report_command.main(ns) == 0
    rep = json.loads((world.ws.root / "pilot" / "reports" / "pilot-check" / "report.json").read_text())
    assert rep["mode"] == "pilot" and rep["slides"] == {"tiled": 3}
    est = rep["estimate"]
    assert est["workers"] == 24 and est["tiling_hours"] > 0 and est["bottleneck_hours"] >= est["tiling_hours"]
    assert (world.ws.root / "pilot" / "reports" / "pilot-check" / "qc_grid_m050.jpg").exists()
    assert not (world.ws.root / "reports").exists()  # 本番の報告の場所は触らない


@pytest.mark.slow
def test_report_lists_exclusions_and_the_lowest_alignment(server, tmp_path):
    ds = build_dataset(tmp_path / "ds", server, n_slides=4, shifted=(1,))
    world = clone_world(ds, tmp_path / "w", {})
    assert run.main(world.args()) == 0
    layout = RunLayout.from_workspace(world.ws)
    summary = report.build_report(world.ws, layout, "x")
    text = (layout.reports / "x" / "report.md").read_text(encoding="utf-8")
    assert summary["exclusions"] == {"mask_misaligned": 1} and summary["slides"] == {"tiled": 3, "excluded": 1}
    assert "mask_misaligned" in text and "TCGA-XX-0001-01Z-00-DX1" in text
    excl = pd.read_csv(layout.reports / "x" / "exclusions.csv", index_col=0)
    assert excl.loc["mask_misaligned"].sum() == 1
    counts = pd.read_csv(layout.reports / "x" / "counts.csv")
    # 除外したスライドのぶんだけ，書いた枚数が選んだ枚数より少ない
    assert counts["planned"].sum() > counts["written"].sum() > 0


def test_report_without_any_tiles_does_not_fail(pristine, tmp_path):
    world = clone_world(pristine, tmp_path, BATCH2)
    layout = RunLayout.from_workspace(world.ws)
    summary = report.build_report(world.ws, layout, "empty")
    assert summary["tiles"] == 0 and summary["images"] == [] and summary["slides"] == {"pending": 6}
    ns = world.args(name="empty2", pilot=False, workers=None)
    assert report_command.main(ns) == 0
    ns.work_dir = tmp_path / "nowhere"
    assert report_command.main(ns) == 2


def test_alignment_table_counts_tiled_slides_that_the_saturation_only_rule_would_exclude():
    slides = pd.DataFrame(
        {
            "slide_barcode": list("abcd"), "project": "P", "mask_match": "exact", "run_status": ["tiled", "tiled", "excluded", "tiled"],
            "run_reason": ["", "", "mask_misaligned", ""], "align_iou": [0.9, 0.8, 0.3, 0.7], "align_iou_sat": [0.3, 0.9, 0.2, 0.45],
            "align_precision": 0.9, "align_recall": 0.9,
        }
    )
    table = report.alignment_table(slides, 0.5)
    assert table["tiled_below_sat_min"] == 2 and table["below_0.5"] == 1  # a と d は，彩度だけなら基準未満だが，タイル化した．c は除外
    assert report.alignment_table(slides.drop(columns="align_iou_sat"))["tiled_below_sat_min"] is None


def test_alignment_table_counts_the_below_threshold_slides_that_the_recall_rule_would_pass():
    slides = pd.DataFrame(
        {
            "slide_barcode": list("abcdef"), "project": "P", "mask_match": "exact", "run_status": ["tiled", "excluded", "excluded", "excluded", "excluded", "tiled"],
            "run_reason": ["", "mask_misaligned", "mask_misaligned", "mask_misaligned", "mask_misaligned", ""],
            "align_iou": [0.9, 0.3, 0.3, 0.3, 0.3, 0.3], "align_precision": [0.95, 0.3, 0.3, 0.01, 0.3, 0.3], "align_recall": [0.99, 0.99, 0.5, 0.99, 0.99, 0.97],
            "align_mask_frac": [0.5, 0.4, 0.4, 0.4, 0.9, 0.4], "align_rule": ["iou", "", "", "", "", "recall"],
        }
    )
    rule = {"recall_min": 0.95, "precision_floor": 0.03, "max_mask_frac": 0.80}
    table = report.alignment_table(slides, 0.5, rule)
    # b と f が条件を満たす（c は recall，d は precision，e はマスクの割合が足りない）．通した規則の内訳も出る
    assert table["recall_rule"] == {**rule, "below_and_passing": 2} and table["rules"] == {"iou": 1, "recall": 1}
    assert "recall_rule" not in report.alignment_table(slides.drop(columns="align_mask_frac"), 0.5, rule)  # 古い表には，マスクの割合の列がない
    assert "recall_rule" not in report.alignment_table(slides, 0.5) and "rules" not in report.alignment_table(slides.drop(columns="align_rule"), 0.5, rule)


def test_report_reads_the_recall_rule_like_run_does(tmp_path):
    # 規則が無効（recall_min が null）なら 0.95 とみなす．ほかの値は設定のとおり（既定は設定ファイルの値）
    assert report.recall_rule_settings(make_config(tmp_path / "a")) == {"recall_min": 0.95, "precision_floor": 0.03, "max_mask_frac": 0.80}
    cfg = make_config(tmp_path / "b", {"tiling": {"align": {"recall_min": 0.9, "recall_precision_floor": 0.05, "recall_max_mask_frac": 0.6}}})
    assert report.recall_rule_settings(cfg) == {"recall_min": 0.9, "precision_floor": 0.05, "max_mask_frac": 0.6}
    # null や範囲外の値は，run と同じ文で SystemExit（TypeError にしない）
    for key in ("recall_precision_floor", "recall_max_mask_frac"):
        with pytest.raises(SystemExit, match=f"設定が正しくない: tiling.align.{key} は数値"):
            report.recall_rule_settings(make_config(tmp_path / "c", {"tiling": {"align": {key: None}}}))
    with pytest.raises(SystemExit, match="tiling.align.recall_max_mask_frac は 0 より大きく 1 以下"):
        report.recall_rule_settings(make_config(tmp_path / "d", {"tiling": {"align": {"recall_max_mask_frac": 1.5}}}))


def test_report_stops_with_exit_code_2_on_a_wrong_recall_setting_before_writing_anything(pristine, tmp_path):
    world = clone_world(pristine, tmp_path, {"tiling": {"align": {"recall_max_mask_frac": None}}})
    layout = RunLayout.from_workspace(world.ws)
    assert report_command.main(world.args(name="x", pilot=False, workers=None)) == 2
    assert not (layout.reports / "x").exists()
    assert "設定が正しくない: tiling.align.recall_max_mask_frac は数値（null にはできない）" in (layout.logs / "report.log").read_text(encoding="utf-8")


def test_estimate_full_run_is_the_larger_of_tiling_and_download_time():
    tp = {"tiled_slides": 10, "slide_seconds_mean": 20.0, "download_mb_per_s": 50.0}
    est = report.estimate_full_run(tp, slides_total=1000, bytes_total=int(1e12), workers=10)
    assert est["tiling_hours"] == pytest.approx(20 * 1000 / 10 / 3600)  # 約 0.56 時間
    assert est["download_hours"] == pytest.approx(1e12 / 50e6 / 3600)  # 約 5.6 時間
    assert est["bottleneck_hours"] == est["download_hours"]
    assert report.estimate_full_run({"tiled_slides": 0}, 10, 10, 1) is None


def test_md_table_and_formatters():
    assert report.md_table(["a", "b"], [[1, 2], ["x", "y"]]) == "| a | b |\n|---|---|\n| 1 | 2 |\n| x | y |"
    assert report.fmt_int(1234567) == "1,234,567" and report.fmt_int(None) == "-" and report.fmt_int(float("nan")) == "-"
    assert batches.Batch(0, "idc", ("a",), 1).slide_ids == ("a",)
