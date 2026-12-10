import fcntl
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pandas as pd
import pytest
import webdataset as wds
import yaml
from PIL import Image, JpegImagePlugin

from pathssl.data.commands import run
from pathssl.data.commands.common import make_workspace
from pathssl.data.core import config
from pathssl.data.core.layout import RunLayout, read_json, write_mark
from pathssl.data.pipeline import batches as batches_module, runner, workers
from pathssl.data.pipeline.batches import Batch, hash_order, load_or_create_batch_plan, plan_batches, plan_signature, select_pilot
from pathssl.data.pipeline.marks import RETRYABLE_REASONS, redact_paths, redaction_pairs, slide_mark
from pathssl.data.pipeline.progress import RunProgress
from pathssl.data.pipeline.settings import RunOptions, RunSettings, align_params_from_config, recipe_changes, tool_versions
from pathssl.data.sources import fetch
from pathssl.data.tiles import align, plan, render
from tests.data.support import pool_jobs
from tests.data.support.gcs_server import GcsLikeServer
from tests.data.support.pipeline_fixtures import BATCH2, build_dataset, clone_world, make_config, outputs_digest

pytestmark = pytest.mark.slow  # 全体の合成データ（full_run）を作るので時間がかかる

# --------------------------------------------------------------------------- バッチの計画・試運転の選び方


def fake_slides(n=60, projects=("TCGA-A", "TCGA-B", "TCGA-C", "TCGA-D", "TCGA-E"), size=1000, gdc=0):
    rows = []
    for i in range(n):
        rows.append(
            {
                "slide_id": f"slide-{i:04d}",
                "project": projects[i % len(projects)] if i % 7 else projects[0],
                "source": "gdc" if i < gdc else "idc",
                "download_bytes": size + (i % 5) * 100,
            }
        )
    return pd.DataFrame(rows)


def test_batches_follow_the_hash_order_and_are_cut_before_exceeding_the_budget():
    df = fake_slides(60)
    batches = plan_batches(df, salt="s", batch_bytes=10_000)
    assert [b.index for b in batches] == list(range(len(batches)))
    flat = [sid for b in batches for sid in b.slide_ids]
    assert flat == hash_order(df["slide_id"], "s") and len(flat) == len(set(flat)) == 60
    size = dict(zip(df["slide_id"], df["download_bytes"]))
    for b in batches:
        assert b.bytes == sum(size[s] for s in b.slide_ids) and b.bytes <= 10_000
    # 次のスライドを足すと超えるから切っている（最後以外）
    for b, nxt in zip(batches, batches[1:]):
        assert b.bytes + size[nxt.slide_ids[0]] > 10_000
    # ソルトが違えば順序も違う
    assert plan_batches(df, salt="t", batch_bytes=10_000)[0].slide_ids != batches[0].slide_ids


def test_every_batch_mixes_projects():
    df = fake_slides(200, size=1000)
    batches = plan_batches(df, salt="moevit-batch-v1", batch_bytes=40_000)
    proj = dict(zip(df["slide_id"], df["project"]))
    assert len(batches) >= 5
    for b in batches[:-1]:  # 最後のバッチは端数なので見ない
        assert len({proj[s] for s in b.slide_ids}) >= 4


def test_gdc_slides_go_into_the_last_batches_and_a_huge_slide_gets_its_own_batch():
    df = fake_slides(20, gdc=4)
    df.loc[df.slide_id == "slide-0010", "download_bytes"] = 50_000
    batches = plan_batches(df, salt="s", batch_bytes=8_000)
    sources = [b.source for b in batches]
    assert sources == ["idc"] * (len(sources) - 1) + ["gdc"]  # idc が先，gdc が最後
    assert set(batches[-1].slide_ids) == {f"slide-{i:04d}" for i in range(4)}
    big = [b for b in batches if "slide-0010" in b.slide_ids][0]
    assert big.slide_ids == ("slide-0010",)


def test_pilot_is_stratified_deterministic_and_has_one_per_project():
    df = fake_slides(120)
    chosen = select_pilot(df, 12, "s")
    assert chosen == select_pilot(df, 12, "s") and chosen == sorted(chosen) and len(chosen) == 12
    proj = dict(zip(df["slide_id"], df["project"]))
    counts = pd.Series([proj[s] for s in chosen]).value_counts()
    assert set(counts.index) == set(df["project"]) and counts.min() >= 1
    # 大きいプロジェクト（0 番が多い）に多く割り当てる
    sizes = df["project"].value_counts()
    assert counts[sizes.idxmax()] == counts.max()
    # n がプロジェクト数と同じなら 1 枚ずつ，少なければその数のプロジェクトから 1 枚ずつ
    one = select_pilot(df, 5, "s")
    assert sorted(proj[s] for s in one) == sorted(set(df["project"]))
    few = select_pilot(df, 3, "s")
    assert len({proj[s] for s in few}) == 3 and len(few) == 3
    assert select_pilot(df, 500, "s") == sorted(df["slide_id"])  # 足りなければ全部
    # ソルトで変わる
    assert select_pilot(df, 12, "other") != chosen


def test_batch_plan_is_saved_and_a_changed_input_is_refused(tmp_path):
    layout = RunLayout(base=tmp_path, root=tmp_path)
    settings = RunSettings.from_config(make_config(tmp_path))
    df = fake_slides(30)
    b1 = load_or_create_batch_plan(layout, df, settings, plan_sig="p1")
    saved = json.loads(layout.batch_plan.read_text())
    assert [Batch.from_json(d) for d in saved["batches"]] == b1 and saved["plan_signature"] == "p1"
    assert load_or_create_batch_plan(layout, df, settings, plan_sig="p1") == b1
    with pytest.raises(SystemExit, match="スライドの集合"):
        load_or_create_batch_plan(layout, df.iloc[:-1], settings, plan_sig="p1")
    with pytest.raises(SystemExit, match="plan の結果"):
        load_or_create_batch_plan(layout, df, settings, plan_sig="p2")
    # 書かない指定では，保存しない
    other = RunLayout(base=tmp_path / "x", root=tmp_path / "x")
    load_or_create_batch_plan(other, df, settings, plan_sig="p1", write=False)
    assert not other.batch_plan.exists()


# --------------------------------------------------------------------------- 実行（合成データ）


def wds_keys(path):
    return [(s["__key__"], s["jpg"]) for s in wds.WebDataset(str(path), shardshuffle=False)]


def test_full_run_writes_shards_tiles_and_slide_table_and_cleans_up(full_run, pristine):
    world, rc = full_run
    assert rc == 0
    root = world.ws.root
    layout = RunLayout.from_workspace(world.ws)
    batches = [Batch.from_json(d) for d in json.loads(layout.batch_plan.read_text())["batches"]]
    assert len(batches) == 3 and [len(b.slide_ids) for b in batches] == [2, 2, 2]
    for b in batches:
        for stage in ("downloaded", "tiled", "sharded", "done"):
            assert read_json(layout.batch_mark(b.index, stage)) is not None
    assert not layout.raw.exists() or not any(layout.raw.iterdir())  # 生データは消えている
    assert not layout.work_batch(0).exists()  # 一時出力も
    # plan が選んだタイルと，書いたタイルが一致する
    expected = []
    for sid in world.ids:
        sel = plan.load_selected(world.ws, sid)
        expected += [f"{sid}_{r.magcode}_{r.x}_{r.y}" for r in sel.itertuples()]
    tiles = pd.concat([pd.read_parquet(p) for p in sorted((root / "tiles").rglob("*.parquet"))], ignore_index=True)
    assert sorted(tiles["key"]) == sorted(expected) and tiles["key"].is_unique
    # シャードを読み戻すとキーも JPEG も parquet と一致する
    for (split, code), g in tiles.groupby(["split", "magcode"]):
        got = {}
        for shard in sorted(g["shard"].unique()):
            for k, v in wds_keys(root / "shards" / split / code / shard):
                got[k] = v
        assert set(got) == set(g["key"])
        assert all(len(got[k]) == n for k, n in zip(g["key"], g["jpeg_bytes"]))
        for k, data in got.items():  # 実際に書いたタイルの JPEG の設定: 392 px，クロマ 4:2:0，品質 90（輝度の量子化表の先頭が 3）
            im = Image.open(io.BytesIO(data))
            assert im.size == (392, 392) and JpegImagePlugin.get_sampling(im) == 2 and im.quantization[0][0] == 3, k
    # ホールドアウトのスライドは holdout に
    hold_ids = {sid for sid, s in zip(pristine.manifest.slide_id, pristine.manifest.split) if s == "holdout"}
    assert set(tiles[tiles.split == "holdout"]["slide_id"]) == hold_ids and set(tiles[tiles.split == "pretrain"]["slide_id"]).isdisjoint(hold_ids)
    # 計画の件数どおり
    caps = plan.load_caps(world.ws)
    for code in ("m050", "m100", "m200"):
        for split in ("pretrain", "holdout"):
            want = caps["targets"][code]["pretrain" if split == "pretrain" else "holdout"]["assigned"]
            assert int(((tiles.split == split) & (tiles.magcode == code)).sum()) == want
    # スライドの表
    table = pd.read_parquet(layout.slides_parquet)
    assert len(table) == 6 and set(table["run_status"]) == {"tiled"} and table["included"].all() and (table["align_iou"] > 0.9).all()
    assert set(table["batch"]) == {0, 1, 2} and (table["n_written_m050"] == table["n_planned_m050"]).all() and table["n_written_m100"].min() > 0
    assert (table["n_levels"] == 3).all() and (table["opened_width"] == 4096).all() and (table["tile_seconds"] > 0).all()
    # 位置合わせの IoU は，求め方ごとの値も表に残る（align_iou は 3 通りの最大．基準以上なら，ペンを除くマスクとの比較はしない）
    variant_cols = ["align_iou_sat", "align_iou_hue", "align_iou_loose"]
    assert (table["align_iou"] == table[variant_cols].max(axis=1)).all() and table["align_iou_nopen"].isna().all()
    assert set(table["align_variant"]) <= {"sat", "hue", "loose"} and all(table[c].dtype == "float64" for c in [*variant_cols, "align_iou_nopen"])
    # 判定の入力（マスクの非背景と画像の組織の割合）と，通した規則も表に残る
    assert set(table["align_rule"]) == {"iou"} and pd.api.types.is_string_dtype(table["align_rule"])
    assert all(table[c].dtype == "float64" and table[c].between(0.01, 1.0).all() for c in ("align_mask_frac", "align_img_frac"))
    # QC 用のサムネイルとマスクの値
    for sid in world.ids:
        assert layout.qc_thumb(sid).exists() and layout.qc_classes(sid).exists()
    # 進捗 JSON とログ
    prog = json.loads((layout.logs / "progress.json").read_text())
    assert prog["slides"]["done"] == 6 and prog["slides"]["fraction"] == 1.0 and prog["batches"]["done"] == 3 and prog["mode"] == "full"
    assert prog["download"]["bytes_done"] == prog["download"]["bytes_total"] > 0
    log = (layout.logs / "run.log").read_text(encoding="utf-8")
    for m in (25, 50, 75, 100):
        assert f"MILESTONE {m}%" in log


def test_rerunning_a_finished_run_does_nothing(full_run, monkeypatch):
    world, _ = full_run
    before = outputs_digest(world.ws.root)
    calls = []
    monkeypatch.setattr(render, "tile_slide", lambda job: calls.append(job) or {})
    server_hits = []
    monkeypatch.setattr(runner.Pipeline, "download_batch", lambda self, b: server_hits.append(b))
    assert run.main(world.args()) == 0
    assert calls == [] and server_hits == [] and outputs_digest(world.ws.root) == before


def test_dry_run_prints_the_plan_and_writes_nothing(pristine, tmp_path, capsys):
    world = clone_world(pristine, tmp_path, BATCH2)
    assert run.main(world.args(dry_run=True)) == 0
    out = capsys.readouterr().out
    assert "バッチ 3 個" in out and "b002" in out
    assert not (world.ws.root / "state").exists() and not (world.ws.root / "logs" / "progress.json").exists() and not (world.ws.root / "logs" / "run.log").exists()


# --- 再開 ---------------------------------------------------------------------


def test_resume_after_a_crash_between_tiling_and_sharding_gives_identical_output(pristine, full_run, tmp_path, monkeypatch):
    clean, _ = full_run
    world = clone_world(pristine, tmp_path, BATCH2)
    real_merge = runner.Pipeline.merge_batch
    state = {"n": 0}

    def crashing_merge(self, b):
        state["n"] += 1
        if state["n"] == 2:  # 2 つ目のバッチのシャードを書く前に落ちる
            raise RuntimeError("simulated crash")
        return real_merge(self, b)

    monkeypatch.setattr(runner.Pipeline, "merge_batch", crashing_merge)
    assert run.main(world.args()) == 1  # 想定外の失敗は終了コード 1．理由はログに残る
    layout = RunLayout.from_workspace(world.ws)
    assert "RuntimeError: simulated crash" in (layout.logs / "run.log").read_text(encoding="utf-8")
    assert read_json(layout.batch_mark(0, "done")) and read_json(layout.batch_mark(1, "tiled")) and not read_json(layout.batch_mark(1, "sharded"))
    # 再開: タイル化はやり直さず（1 つ目のバッチは完了済み，2 つ目はタイル化済み），シャードから続ける
    monkeypatch.setattr(runner.Pipeline, "merge_batch", real_merge)
    tiled = []
    real_tile = render.tile_slide
    monkeypatch.setattr(render, "tile_slide", lambda job: tiled.append(job.batch) or real_tile(job))
    assert run.main(world.args()) == 0
    assert tiled == [2, 2]  # 3 つ目のバッチの 2 枚だけ
    assert outputs_digest(world.ws.root) == outputs_digest(clean.ws.root)


def test_resume_after_a_crash_in_the_middle_of_tiling_redoes_only_the_unfinished_slides(pristine, full_run, tmp_path, monkeypatch):
    clean, _ = full_run
    world = clone_world(pristine, tmp_path, BATCH2)
    real_tile = render.tile_slide
    seen = []

    def crashing_tile(job):
        seen.append(job.slide_id)
        if len(seen) == 2:  # 1 バッチ目の 2 枚目の途中で止まる（印は付かない）
            raise KeyboardInterrupt
        return real_tile(job)

    monkeypatch.setattr(render, "tile_slide", crashing_tile)
    assert run.main(world.args()) == 130
    layout = RunLayout.from_workspace(world.ws)
    assert not read_json(layout.batch_mark(0, "tiled"))
    done_first = [sid for sid in seen if read_json(layout.slide_state(sid))]
    assert len(done_first) == 1
    redo = []
    monkeypatch.setattr(render, "tile_slide", lambda job: redo.append(job.slide_id) or real_tile(job))
    assert run.main(world.args()) == 0
    assert done_first[0] not in redo and len(redo) == 5
    assert outputs_digest(world.ws.root) == outputs_digest(clean.ws.root)


def test_resume_after_a_crash_before_cleanup_just_cleans_up(pristine, tmp_path, monkeypatch):
    world = clone_world(pristine, tmp_path, BATCH2)
    real_cleanup = runner.Pipeline.cleanup_batch
    monkeypatch.setattr(runner.Pipeline, "cleanup_batch", lambda self, b: (_ for _ in ()).throw(RuntimeError("crash")))
    assert run.main(world.args()) == 1
    layout = RunLayout.from_workspace(world.ws)
    assert read_json(layout.batch_mark(0, "sharded")) and not read_json(layout.batch_mark(0, "done")) and layout.raw_batch(0).exists()
    monkeypatch.setattr(runner.Pipeline, "cleanup_batch", real_cleanup)
    assert run.main(world.args()) == 0
    assert not layout.raw_batch(0).exists() and read_json(layout.batch_mark(0, "done"))


def make_pipeline(world, **opts):
    args = world.args(**opts)
    ws = make_workspace(args)
    layout = RunLayout.from_workspace(ws, pilot=args.pilot is not None)
    settings = RunSettings.from_config(ws.cfg)
    slides, instances, base, _ = run.load_inputs(ws, layout, args)
    batches = load_or_create_batch_plan(layout, slides, settings, plan_sig=plan_signature(ws.plan / "caps.json"))
    pipe = runner.Pipeline(ws, layout, slides, instances, settings, RunOptions(**{k: v for k, v in opts.items() if k in ("pilot", "max_batches")}), batches, base)
    return pipe, layout


def test_a_partly_downloaded_batch_is_completed_without_refetching_finished_files(pristine, server, tmp_path):
    world = clone_world(pristine, tmp_path, BATCH2)
    pipe, layout = make_pipeline(world)
    pipe.progress = RunProgress(None, mode="full", total_slides=6, start_done=0, total_bytes=1, prior_bytes=0, n_batches=3, batches_done=0, milestones=())
    b0 = pipe.batches[0]
    pipe.download_batch(b0)
    # 実行が途中で死んだ跡を作る: 取得の印がなく，1 枚のスライドは印も本体もなく，もう 1 枚は書きかけ
    victim, keeper = b0.slide_ids
    layout.batch_mark(0, "downloaded").unlink()
    layout.download_state(victim).unlink()
    for f in pipe._fetches(b0, victim):
        f.dest.unlink()
    stray = layout.raw_batch(0) / keeper / "stray.dcm.part"
    stray.write_bytes(b"half")
    before = len(server.requests)
    assert run.main(world.args(streams=1)) == 0
    assert not stray.exists()
    requested = server.requests[before:]
    victim_paths = {"/" + f.url.split("/", 3)[3] for f in pipe._fetches(b0, victim)}
    keeper_paths = {"/" + f.url.split("/", 3)[3] for f in pipe._fetches(b0, keeper)}
    assert victim_paths <= set(requested) and not (keeper_paths & set(requested))  # 済んだスライドは取り直さない
    assert len(requested) == len(set(requested))  # どのファイルも 1 度だけ
    assert read_json(layout.batch_mark(0, "done"))


# --- 止まった理由はログに残る ----------------------------------------------------------


def test_a_failure_in_the_download_thread_is_logged_and_stops_the_run_with_an_error_not_an_interrupt(pristine, tmp_path, monkeypatch):
    """バッチ 0 のタイル化の最中に，先読みのバッチ 1 の取得が OSError(28) で落ちる．以前は「中断」（130）として黙って止まり，原因はどこにも残らなかった．"""
    world = clone_world(pristine, tmp_path, BATCH2)
    real_download, real_prefetch, real_tile = runner.Pipeline.download_batch, runner.Pipeline._prefetch, render.tile_slide
    tiling_started, prefetch_ended = threading.Event(), threading.Event()

    def failing_download(self, b):
        if b.index == 1:
            assert tiling_started.wait(60)  # バッチ 0 のタイル化が始まってから落ちる
            raise OSError(28, "No space left on device")
        return real_download(self, b)

    def prefetch_then_signal(self, todo, ready):
        real_prefetch(self, todo, ready)
        prefetch_ended.set()  # 失敗を控えて止める合図を立てた後

    def slow_tile(job):
        tiling_started.set()
        assert prefetch_ended.wait(60)
        return real_tile(job)

    monkeypatch.setattr(runner.Pipeline, "download_batch", failing_download)
    monkeypatch.setattr(runner.Pipeline, "_prefetch", prefetch_then_signal)
    monkeypatch.setattr(render, "tile_slide", slow_tile)
    assert run.main(world.args()) == 1
    log = (RunLayout.from_workspace(world.ws).logs / "run.log").read_text(encoding="utf-8")
    assert "OSError: [Errno 28] No space left on device" in log and "Traceback" in log
    assert "中断した" not in log and "run が失敗して止まった" in log
    assert log.count("Traceback") == 1  # 同じ失敗を二重に記録しない（取得のスレッドで 1 度）


def test_a_second_run_while_one_is_active_is_refused_with_a_logged_reason(pristine, tmp_path):
    world = clone_world(pristine, tmp_path, BATCH2)
    layout = RunLayout.from_workspace(world.ws)
    with workers.RunLock(layout.lock_file):
        assert run.main(world.args()) == 2
    assert "別の run が動いている" in (layout.logs / "run.log").read_text(encoding="utf-8")


def test_a_refused_second_run_does_not_touch_the_batch_plan(pristine, tmp_path):
    """別の run が動いている間は，--allow-recipe-change を付けても計画（recipe の記録）を書き換えない（以前は，ロックを取る前に書いていた）．"""
    world = clone_world(pristine, tmp_path, BATCH2)
    layout = RunLayout.from_workspace(world.ws)
    assert run.main(world.args(max_batches=1)) == 0
    before = layout.batch_plan.read_bytes()
    make_config(tmp_path, {**BATCH2, "tiles": {"jpeg_quality": 85}})
    ns = world.args()
    ns.allow_recipe_change = True
    with workers.RunLock(layout.lock_file):
        assert run.main(ns) == 2
    assert "別の run が動いている" in (layout.logs / "run.log").read_text(encoding="utf-8")
    assert layout.batch_plan.read_bytes() == before


def test_a_bad_setting_is_reported_with_exit_code_2(pristine, tmp_path):
    world = clone_world(pristine, tmp_path, {**BATCH2, "tiles": {"level_slack": 0.5}})
    assert run.main(world.args()) == 2
    assert "tiles.level_slack" in (RunLayout.from_workspace(world.ws).logs / "run.log").read_text(encoding="utf-8")


# --- 除外・失敗 ------------------------------------------------------------------


def test_a_download_failure_excludes_that_slide_and_the_run_continues(pristine, server, tmp_path):
    world = clone_world(pristine, tmp_path, BATCH2)
    bad = world.ids[1]
    inst = pd.read_parquet(world.ws.idc_instances_parquet)
    url = inst.loc[inst.slide_id == bad, "url"].iloc[0]
    path = "/" + url.split("/", 3)[3]
    saved = server.files.pop(path)
    try:
        assert run.main(world.args()) == 4  # 取り直せるかもしれない除外が残っている
    finally:
        server.files[path] = saved
    layout = RunLayout.from_workspace(world.ws)
    table = pd.read_parquet(layout.slides_parquet).set_index("slide_id")
    assert table.loc[bad, "run_status"] == "excluded" and table.loc[bad, "exclude_reason"] == "download_failed" and not table.loc[bad, "included"]
    assert "404" in table.loc[bad, "run_error"]
    assert (table.drop(index=bad)["run_status"] == "tiled").all()
    tiles = pd.concat([pd.read_parquet(p) for p in (world.ws.root / "tiles").rglob("*.parquet")])
    assert bad not in set(tiles["slide_id"]) and tiles["slide_id"].nunique() == 5
    prog = json.loads((layout.logs / "progress.json").read_text())
    assert prog["slides"]["done"] == 6 and prog["slides"]["failed"] == 1 and prog["excluded_this_run"] == {"download_failed": 1}


def test_a_misaligned_mask_is_excluded_with_a_picture(server, tmp_path):
    ds = build_dataset(tmp_path / "ds", server, n_slides=4, shifted=(1,))
    world = clone_world(ds, tmp_path / "w", {})
    assert run.main(world.args()) == 0
    layout = RunLayout.from_workspace(world.ws)
    table = pd.read_parquet(layout.slides_parquet).set_index("slide_id")
    bad = ds.ids[1]
    assert table.loc[bad, "exclude_reason"] == "mask_misaligned" and table.loc[bad, "align_iou"] < 0.5
    assert (table.drop(index=bad)["align_iou"] > 0.9).all() and (table.drop(index=bad)["run_status"] == "tiled").all()
    # 彩度の大津の二値化だけの規則（align_iou_sat >= 基準）で絞っても，同じスライドが残る．基準未満だったので，ペンを除くマスクとの IoU もある
    assert table["align_iou_sat"].ge(0.5).tolist() == table["run_status"].eq("tiled").tolist()
    assert table.loc[bad, "align_iou"] >= table.loc[bad, ["align_iou_sat", "align_iou_hue", "align_iou_loose"]].max() and table.loc[bad, "align_iou_nopen"] >= 0
    pngs = list(layout.misaligned_dir().glob("*.png"))
    assert len(pngs) == 1 and pngs[0].name.startswith(f"TCGA-XX-0001-01Z-00-DX1_{bad[:8]}")
    tiles = pd.concat([pd.read_parquet(p) for p in (world.ws.root / "tiles").rglob("*.parquet")])
    assert bad not in set(tiles["slide_id"])


def test_retry_failed_moves_download_failures_of_finished_batches_into_a_new_batch(pristine, server, tmp_path):
    world = clone_world(pristine, tmp_path, BATCH2)
    bad = world.ids[1]
    inst = pd.read_parquet(world.ws.idc_instances_parquet)
    path = "/" + inst.loc[inst.slide_id == bad, "url"].iloc[0].split("/", 3)[3]
    saved = server.files.pop(path)
    try:
        assert run.main(world.args()) == 4
    finally:
        server.files[path] = saved  # 取得先が直った
    layout = RunLayout.from_workspace(world.ws)
    assert pd.read_parquet(layout.slides_parquet).set_index("slide_id").loc[bad, "exclude_reason"] == "download_failed"
    before_batches = json.loads(layout.batch_plan.read_text())["batches"]
    assert run.main(world.args()) == 4  # 指定なしでは，完了したバッチの失敗は取り直さない（除外は残るので，終了コードも 4 のまま）
    assert pd.read_parquet(layout.slides_parquet).set_index("slide_id").loc[bad, "exclude_reason"] == "download_failed"
    assert run.main(world.args(retry_failed=True)) == 0
    plan_doc = json.loads(layout.batch_plan.read_text())
    assert len(plan_doc["batches"]) == len(before_batches) + 1 and plan_doc["batches"][-1]["slides"] == [bad]
    assert all(bad not in b["slides"] for b in plan_doc["batches"][:-1])
    table = pd.read_parquet(layout.slides_parquet).set_index("slide_id")
    assert table.loc[bad, "run_status"] == "tiled" and table.loc[bad, "exclude_reason"] == "" and int(table.loc[bad, "batch"]) == len(before_batches)
    tiles = pd.concat([pd.read_parquet(p) for p in (world.ws.root / "tiles").rglob("*.parquet")])
    assert bad in set(tiles["slide_id"]) and tiles["key"].is_unique
    # 3 度目は何も起きない
    digest = outputs_digest(world.ws.root)
    assert run.main(world.args(retry_failed=True)) == 0 and outputs_digest(world.ws.root) == digest


def test_a_crash_while_moving_retry_slides_never_leaves_a_slide_without_a_mark_or_a_batch(pristine, server, tmp_path, monkeypatch):
    """計画の更新と印の削除の間で落ちても，除外の印は残っている（以前は，印を先に消していたので，どの印もないまま元の完了済みのバッチに残り，
    以後の --retry-failed も見つけられなかった）．"""
    world = clone_world(pristine, tmp_path, BATCH2)
    bad = world.ids[1]
    path = "/" + pd.read_parquet(world.ws.idc_instances_parquet).query("slide_id == @bad")["url"].iloc[0].split("/", 3)[3]
    saved = server.files.pop(path)
    try:
        assert run.main(world.args()) == 4
    finally:
        server.files[path] = saved  # 取得先が直った
    layout = RunLayout.from_workspace(world.ws)
    real_write, armed = write_mark, {"on": True}

    def crash_after_the_plan_is_written(p, obj):
        real_write(p, obj)
        if armed["on"] and Path(p).name == "batches.json":
            raise RuntimeError("simulated crash after the plan was written")

    monkeypatch.setattr(batches_module, "write_mark", crash_after_the_plan_is_written)
    assert run.main(world.args(retry_failed=True)) == 1
    plan_doc = json.loads(layout.batch_plan.read_text())
    assert plan_doc["batches"][-1]["slides"] == [bad] and all(bad not in b["slides"] for b in plan_doc["batches"][:-1])  # 新しい計画は書かれている
    mark = read_json(layout.slide_state(bad))
    assert mark["status"] == "excluded" and mark["reason"] == "download_failed"  # 印は残っている
    armed["on"] = False
    assert run.main(world.args()) == 0  # 続きから: 新しいバッチで取り直される
    table = pd.read_parquet(layout.slides_parquet).set_index("slide_id")
    assert table.loc[bad, "run_status"] == "tiled" and table.loc[bad, "exclude_reason"] == ""


def test_retry_reason_brings_back_slides_excluded_for_a_reason_that_a_config_change_fixes(server, tmp_path):
    ds = build_dataset(tmp_path / "ds", server, n_slides=4, partial=(2,))
    world = clone_world(ds, tmp_path / "w", {})
    assert run.main(world.args()) == 0
    layout = RunLayout.from_workspace(world.ws)
    bad = ds.ids[2]
    table = pd.read_parquet(layout.slides_parquet).set_index("slide_id")
    assert table.loc[bad, "exclude_reason"] == "mask_misaligned" and table.loc[bad, "align_iou"] < 0.5
    assert run.main(world.args(retry_failed=True)) == 0  # 既定の取り直しの対象ではない
    assert pd.read_parquet(layout.slides_parquet).set_index("slide_id").loc[bad, "exclude_reason"] == "mask_misaligned"
    # 位置が合っているマスクを通す設定にして（レシピのファイルを書き換える），この理由を取り直す
    make_config(tmp_path / "w", {"tiling": {"mask_precision_min": 0.85, "workers": 1, "align": {"min_side": 500}}})
    ns = world.args(retry_failed=True)
    ns.retry_reason = ["mask_misaligned"]
    assert run.main(ns) == 2  # 位置合わせの設定を変えたので，意図した変更だと伝えるまで進めない
    assert "align.precision_min（tiling.mask_precision_min）: None → 0.85" in (layout.logs / "run.log").read_text(encoding="utf-8")
    ns.allow_recipe_change = True
    assert run.main(ns) == 0
    assert [h["recipe"]["align"]["precision_min"] for h in json.loads(layout.batch_plan.read_text())["recipe_history"]] == [None, 0.85]
    table = pd.read_parquet(layout.slides_parquet).set_index("slide_id")
    assert table.loc[bad, "run_status"] == "tiled" and table.loc[bad, "align_iou"] < 0.5 and table.loc[bad, "exclude_reason"] == ""
    assert table.loc[bad, "batch"] == 1  # このデータは 1 バッチ（番号 0）．取り直したものは，その次の新しいバッチ


def test_retry_reason_with_the_recall_rule_brings_back_a_mask_that_covers_a_thinly_detected_tissue(tmp_path):
    """``--retry-reason mask_misaligned --allow-recipe-change`` で，recall の規則を有効にして取り直す．組織の検出が薄いスライド（IoU・precision は低く，recall は高い）は通り，
    位置のずれたマスクは除外のまま．以前に処理した分は元の recipe のまま残り，取り直した分だけ新しい recipe になる．

    ``pale`` のスライドの SVS は，共有のサーバーにある同じ番号のスライドとは中身が違うので，共有のサーバーには載せず，このテストだけのサーバーで配る．"""
    with GcsLikeServer({}) as server:
        ds = build_dataset(tmp_path / "ds", server, n_slides=5, shifted=(1,), pale=(3,))
        world = clone_world(ds, tmp_path / "w", {})
        assert run.main(world.args()) == 0
        layout = RunLayout.from_workspace(world.ws)
        wrong, pale, kept = ds.ids[1], ds.ids[3], ds.ids[0]
        table = pd.read_parquet(layout.slides_parquet).set_index("slide_id")
        for sid in (wrong, pale):
            assert table.loc[sid, "exclude_reason"] == "mask_misaligned" and table.loc[sid, "align_iou"] < 0.5 and table.loc[sid, "align_rule"] == ""
        assert table.loc[pale, "align_recall"] > 0.95 and table.loc[pale, "align_precision"] < 0.5 and 0.1 < table.loc[pale, "align_mask_frac"] < 0.8
        assert table.loc[wrong, "align_recall"] < 0.5
        assert (table.drop(index=[wrong, pale])["align_rule"] == "iou").all()
        old_sha = table.loc[kept, "recipe_sha256"]
        assert run.main(world.args(retry_failed=True)) == 0 and pd.read_parquet(layout.slides_parquet).set_index("slide_id").loc[pale, "exclude_reason"] == "mask_misaligned"
        # 規則を有効にする（レシピのファイルを書き換える）．recipe が変わるので，意図した変更だと伝えるまで進めない（計画の表示も同じ）
        make_config(tmp_path / "w", {"tiling": {"workers": 1, "align": {"min_side": 500, "recall_min": 0.95}}})
        ns = world.args()
        ns.retry_reason = ["mask_misaligned"]
        assert run.main(ns) == 2
        log = (layout.logs / "run.log").read_text(encoding="utf-8")
        assert "align.recall_min（tiling.align.recall_min）: - → 0.95" in log and "--allow-recipe-change" in log
        ns.dry_run = True
        assert run.main(ns) == 2
        # 計画の表示だけなら，何も書かない
        before = layout.batch_plan.read_bytes()
        ns.allow_recipe_change = True
        assert run.main(ns) == 0 and layout.batch_plan.read_bytes() == before
        ns.dry_run = False
        assert run.main(ns) == 0
        table = pd.read_parquet(layout.slides_parquet).set_index("slide_id")
        assert table.loc[pale, "run_status"] == "tiled" and table.loc[pale, "exclude_reason"] == "" and table.loc[pale, "align_rule"] == "recall"
        assert table.loc[pale, "align_iou"] < 0.5 and table.loc[pale, "align_recall"] > 0.95  # 指標は規則に依らず同じ
        assert table.loc[wrong, "run_status"] == "excluded" and table.loc[wrong, "exclude_reason"] == "mask_misaligned" and table.loc[wrong, "align_rule"] == ""
        assert table.loc[wrong, "align_recall"] < 0.5
        assert (table.drop(index=[wrong, pale])["align_rule"] == "iou").all() and table.loc[kept, "recipe_sha256"] == old_sha != table.loc[pale, "recipe_sha256"]
        plan_doc = json.loads(layout.batch_plan.read_text())
        assert [("recall_min" in h["recipe"]["align"]) for h in plan_doc["recipe_history"]] == [False, True]
        assert plan_doc["recipe"]["align"]["recall_min"] == 0.95 and plan_doc["recipe_sha256"] == table.loc[pale, "recipe_sha256"]
        assert sorted(plan_doc["batches"][-1]["slides"]) == sorted([wrong, pale])  # 取り直した 2 枚は，新しいバッチ
        tiles = pd.concat([pd.read_parquet(p) for p in (world.ws.root / "tiles").rglob("*.parquet")])
        assert pale in set(tiles["slide_id"]) and wrong not in set(tiles["slide_id"]) and tiles["key"].is_unique
        log = (layout.logs / "run.log").read_text(encoding="utf-8")
        assert "位置合わせ TCGA-XX-0003-01Z-00-DX1（recall の規則で通した）" in log
        assert "recall の規則を満たさない（recall 0." in log  # 除外のままのスライドは，満たしていない条件が出る
        # 取り直しが済んだあと，--retry-reason を付けずに再実行すれば，計画も出力も変わらない
        plan_after, digest = layout.batch_plan.read_bytes(), outputs_digest(world.ws.root)
        assert run.main(world.args()) == 0
        assert layout.batch_plan.read_bytes() == plan_after and outputs_digest(world.ws.root) == digest
        # --retry-reason を付けたままの再実行は，今も除外のスライドを，また新しいバッチに移して取り直す（出力は変わらない）
        batches_before = [b["slides"] for b in json.loads(plan_after)["batches"]]
        assert run.main(ns) == 0
        batches_again = [b["slides"] for b in json.loads(layout.batch_plan.read_text())["batches"]]
        assert len(batches_again) == len(batches_before) + 1 and batches_again[-1] == [wrong] and batches_again[-2] == [pale]
        assert outputs_digest(world.ws.root) == digest
        table = pd.read_parquet(layout.slides_parquet).set_index("slide_id")
        assert table.loc[wrong, "exclude_reason"] == "mask_misaligned" and table.loc[pale, "align_rule"] == "recall"


def test_missing_plan_stops_unless_allowed(pristine, tmp_path):
    world = clone_world(pristine, tmp_path, BATCH2)
    victim = world.ids[2]
    plan.selected_path(world.ws, victim).unlink()
    assert run.main(world.args()) == 2
    assert not (world.ws.root / "state" / "batches.json").exists()
    assert run.main(world.args(allow_missing_plan=True)) == 0
    layout = RunLayout.from_workspace(world.ws)
    table = pd.read_parquet(layout.slides_parquet).set_index("slide_id")
    assert len(table) == 6 and table.loc[victim, "exclude_reason"] == "no_plan" and not table.loc[victim, "included"]
    assert (table.drop(index=victim)["run_status"] == "tiled").all()
    assert sum(len(b["slides"]) for b in json.loads(layout.batch_plan.read_text())["batches"]) == 5


def test_a_missing_manifest_or_caps_is_reported_not_raised(pristine, tmp_path):
    world = clone_world(pristine, tmp_path, BATCH2)
    (world.ws.root / "plan" / "caps.json").unlink()
    assert run.main(world.args()) == 2
    world.ws.slides_parquet.unlink()
    assert run.main(world.args()) == 2


def test_changing_the_plan_after_starting_is_refused(pristine, tmp_path):
    world = clone_world(pristine, tmp_path, BATCH2)
    assert run.main(world.args(max_batches=1)) == 0
    caps = world.ws.root / "plan" / "caps.json"
    doc = json.loads(caps.read_text())
    doc["targets"]["m050"]["cap"] += 1
    caps.write_text(json.dumps(doc))
    assert run.main(world.args()) == 2  # 前提の食い違いは終了コード 2．理由はログにも残る
    assert "plan の結果" in (RunLayout.from_workspace(world.ws).logs / "run.log").read_text(encoding="utf-8")


def test_max_batches_stops_after_that_many_batches_and_resumes_later(pristine, full_run, tmp_path):
    clean, _ = full_run
    world = clone_world(pristine, tmp_path, BATCH2)
    layout = RunLayout.from_workspace(world.ws)
    assert run.main(world.args(max_batches=1)) == 0
    assert read_json(layout.batch_mark(0, "done")) and not read_json(layout.batch_mark(1, "downloaded"))
    assert not layout.raw_batch(1).exists()  # 先読みもしない
    assert run.main(world.args()) == 0
    assert outputs_digest(world.ws.root) == outputs_digest(clean.ws.root)


# --- ディスク・TRIM ---------------------------------------------------------------


def test_at_most_two_raw_batches_are_on_disk_at_any_time(pristine, tmp_path):
    for limit in (1, 2):
        world = clone_world(pristine, tmp_path / f"limit{limit}", {**BATCH2, "batching": {**BATCH2["batching"], "max_raw_batches": limit}})
        layout = RunLayout.from_workspace(world.ws)
        peak = {"n": 0}
        stop = threading.Event()

        def watch():
            while not stop.is_set():
                if layout.raw.is_dir():
                    peak["n"] = max(peak["n"], sum(1 for p in layout.raw.iterdir() if p.is_dir() and p.name.startswith("b")))
                time.sleep(0.002)

        t = threading.Thread(target=watch, daemon=True)
        t.start()
        try:
            assert run.main(world.args()) == 0
        finally:
            stop.set()
            t.join()
        assert 1 <= peak["n"] <= limit


def test_downloads_do_not_start_while_free_space_is_below_the_limit(pristine, tmp_path):
    world = clone_world(pristine, tmp_path, BATCH2)
    pipe, layout = make_pipeline(world)
    free = {"bytes": 100}
    pipe.guard = fetch.DiskGuard(tmp_path, 1_000, free_fn=lambda: free["bytes"], poll_s=0.02)
    pipe.settings = RunSettings.from_config(world.ws.cfg)
    started = []
    pipe.download_batch = lambda b: started.append(b.index)
    ready = {b.index: threading.Event() for b in pipe.batches}
    t = threading.Thread(target=pipe._prefetch, args=(pipe.batches, ready), daemon=True)
    t.start()
    time.sleep(0.4)
    assert started == [] and not any(e.is_set() for e in ready.values())  # 空きが下限未満の間は 1 つも取り始めない
    free["bytes"] = 10_000
    t.join(timeout=10)
    assert started == [0, 1, 2] and all(e.is_set() for e in ready.values())


def test_trim_runs_after_the_raw_files_are_removed_and_a_failure_is_not_fatal(pristine, tmp_path):
    log = tmp_path / "trim.log"
    script = tmp_path / "trim.sh"
    raw0 = tmp_path / "ok" / "work" / "raw" / "b000"
    work0 = tmp_path / "ok" / "work" / "work" / "tiles" / "b000"
    script.write_text(f'#!/bin/sh\nif [ -d "{raw0}" ] || [ -d "{work0}" ]; then echo still-there >> {log}; else echo raw-and-work-gone >> {log}; fi\n')
    script.chmod(0o755)
    world = clone_world(pristine, tmp_path / "ok", {**BATCH2, "download": {"fstrim_cmd": str(script)}})
    assert run.main(world.args(max_batches=1)) == 0
    assert log.read_text().split() == ["raw-and-work-gone"]  # 生データだけでなく，一時出力も消えてから TRIM する
    done = read_json(RunLayout.from_workspace(world.ws).batch_mark(0, "done"))
    assert done["trim"]["ran"] and done["trim"]["returncode"] == 0
    # 失敗しても続ける
    bad = clone_world(pristine, tmp_path / "bad", {**BATCH2, "download": {"fstrim_cmd": "/nonexistent/fstrim -v /x"}})
    assert run.main(bad.args(max_batches=1)) == 0
    done_bad = read_json(RunLayout.from_workspace(bad.ws).batch_mark(0, "done"))
    assert done_bad["trim"]["ran"] and done_bad["trim"]["returncode"] is None
    r = workers.run_trim("sh -c 'echo nope >&2; exit 3'")
    assert r["returncode"] == 3 and "nope" in r["output"]
    assert workers.run_trim("") == {"ran": False} and workers.run_trim(()) == {"ran": False}
    assert workers.run_trim(("sh", "-c", "exit 0"))["returncode"] == 0  # 分けた引数でも実行できる


def test_a_malformed_trim_command_fails_at_startup_and_never_breaks_the_cleanup(pristine, tmp_path):
    """閉じていない引用符で shlex.split が ValueError になる．以前は，生データを消した後の後始末で落ち，再実行のたびに同じ所で落ちた．"""
    bad = "sudo -n fstrim -v '/mnt"
    with pytest.raises(ValueError, match="download.fstrim_cmd を解釈できない"):
        RunSettings.from_config(make_config(tmp_path / "s", {"download": {"fstrim_cmd": bad}}))
    result = workers.run_trim(bad)  # 直接呼んでも，例外にしない
    assert result["ran"] and result["returncode"] is None and "No closing quotation" in result["output"]
    world = clone_world(pristine, tmp_path / "w", {**BATCH2, "download": {"fstrim_cmd": bad}})
    assert run.main(world.args()) == 2  # 開始時に，理由つきで止まる
    layout = RunLayout.from_workspace(world.ws)
    assert "download.fstrim_cmd を解釈できない" in (layout.logs / "run.log").read_text(encoding="utf-8")
    assert not layout.raw.exists()  # 何も取り始めていない


# --- 試運転 ----------------------------------------------------------------------


def test_pilot_writes_a_separate_tree_with_the_same_per_slide_behaviour(pristine, full_run, tmp_path):
    clean, _ = full_run
    world = clone_world(pristine, tmp_path, BATCH2)
    assert run.main(world.args(pilot=3)) == 0
    root = world.ws.root
    pilot = root / "pilot"
    assert (pilot / "state" / "batches.json").exists() and (pilot / "slides.parquet").exists() and (pilot / "logs" / "run.log").exists()
    assert not (root / "state").exists() and not (root / "shards").exists() and not (root / "tiles").exists()
    table = pd.read_parquet(pilot / "slides.parquet")
    assert len(table) == 3 and set(table["run_status"]) == {"tiled"} and set(table["project"]) == {"TCGA-AAA", "TCGA-BBB"}
    pilot_tiles = pd.concat([pd.read_parquet(p) for p in sorted((pilot / "tiles").rglob("*.parquet"))])
    full_tiles = pd.concat([pd.read_parquet(p) for p in sorted((clean.ws.root / "tiles").rglob("*.parquet"))])
    sub = full_tiles[full_tiles["slide_id"].isin(set(table["slide_id"]))]
    # 同じスライドは，本番と同じタイル・同じ JPEG の大きさ（バッチが違うので順序とシャードだけが違う）
    a = pilot_tiles.drop(columns=["shard"]).sort_values("key").reset_index(drop=True)
    b = sub.drop(columns=["shard"]).sort_values("key").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    # 試運転のあとに本番を始めても，試運転の出力は使わない
    assert run.main(world.args(max_batches=1)) == 0
    assert (root / "state" / "batches.json").exists()
    assert len(json.loads((root / "state" / "batches.json").read_text())["batches"]) == 3


def test_pilot_rejects_nonsense_and_works_with_more_slides_than_exist(pristine, tmp_path):
    world = clone_world(pristine, tmp_path, BATCH2)
    assert run.main(world.args(pilot=0)) == 2
    assert run.main(world.args(pilot=100)) == 0
    assert len(pd.read_parquet(world.ws.root / "pilot" / "slides.parquet")) == 6


# --- ロック・プール ----------------------------------------------------------------


def test_a_second_run_in_the_same_place_is_refused(tmp_path):
    lock = tmp_path / "state" / "run.lock"
    with workers.RunLock(lock):
        with pytest.raises(SystemExit, match="別の run"):
            with workers.RunLock(lock):
                pass
    with workers.RunLock(lock):  # 解放されている
        pass


def _square_or_crash(x):
    if x == 3:
        os._exit(1)  # ワーカーが異常終了する
    return x * x


def _square(x):
    return x * x


def test_run_jobs_collects_results_and_reports_a_crashed_worker():
    got = {}
    workers.run_jobs(_square, list(range(10)), 2, lambda j, r: got.__setitem__(j, r), lambda j, e: None)
    assert got == {i: i * i for i in range(10)}
    got.clear()
    with pytest.raises(BrokenProcessPool):
        workers.run_jobs(_square_or_crash, list(range(10)), 2, lambda j, r: got.__setitem__(j, r), lambda j, e: None)
    # 同じプロセスで順に
    got.clear()
    workers.run_jobs(_square, [1, 2, 3], 1, lambda j, r: got.__setitem__(j, r), lambda j, e: None)
    assert got == {1: 1, 2: 4, 3: 9}


# --- 本体が死んだときにワーカーを残さない -----------------------------------------------------

POOL_MAIN = textwrap.dedent(
    """
    import os, sys, time
    from pathlib import Path
    from pathssl.data.pipeline import workers

    def job(i):
        (Path(sys.argv[1]) / f"worker-{os.getpid()}").write_text("")
        time.sleep(120)  # 本体が死ななければ，ずっと動いている

    if __name__ == "__main__":
        workers.run_jobs(job, list(range(12)), 3, lambda j, r: None, lambda j, e: None)
    """
)


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] not in ("Z", "X")  # ゾンビは死んでいる
    except OSError:
        return False


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL], ids=["SIGTERM", "SIGKILL"])
def test_pool_workers_do_not_outlive_a_killed_main_process(tmp_path, sig):
    """本体を ``kill`` / ``kill -9`` しても，ワーカーが孤児として残らない（以前は，キューに残った仕事を続けてから止まっていた）．"""
    script = tmp_path / "pool_main.py"
    script.write_text(POOL_MAIN, encoding="utf-8")
    rec = tmp_path / "rec"
    rec.mkdir()
    proc = subprocess.Popen([sys.executable, str(script), str(rec)])
    pids: list[int] = []
    try:
        deadline = time.monotonic() + 90
        while len(list(rec.glob("worker-*"))) < 3 and time.monotonic() < deadline:
            time.sleep(0.1)
        pids = [int(p.name.split("-")[1]) for p in rec.glob("worker-*")]
        assert len(pids) == 3 and all(_alive(p) for p in pids)
        os.kill(proc.pid, sig)
        proc.wait(timeout=30)
        deadline = time.monotonic() + 5
        while any(_alive(p) for p in pids) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert [p for p in pids if _alive(p)] == []
    finally:
        for p in pids:  # 失敗しても孤児を残さない
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass
        if proc.poll() is None:
            proc.kill()


def test_pool_workers_ask_to_die_with_the_parent_and_hold_the_worker_lock(tmp_path):
    lock = tmp_path / "state" / "workers.lock"
    lock.parent.mkdir()
    got = []
    workers.run_jobs(pool_jobs.pdeathsig, [0], 1, lambda j, r: got.append(r), lambda j, e: got.append(e), force_pool=True)
    assert got == [signal.SIGKILL]
    held = []
    workers.run_jobs(pool_jobs.holds_shared_lock, [str(lock)], 1, lambda j, r: held.append(r), lambda j, e: held.append(e), force_pool=True, lock_path=lock)
    assert held == [True]  # ワーカーが共有ロックを持っている
    assert workers.wait_for_stragglers(lock, timeout_s=5) is False  # 終わったので待たずに取れる


def test_a_restart_waits_for_straggling_workers_and_gives_up_after_the_timeout(tmp_path):
    lock = tmp_path / "state" / "workers.lock"
    lock.parent.mkdir()
    fd = os.open(lock, os.O_CREAT | os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_SH)  # 前回のワーカーが残っている
    try:
        t0 = time.monotonic()
        threading.Timer(0.5, lambda: os.close(fd)).start()  # 0.5 秒後に終わる
        assert workers.wait_for_stragglers(lock, timeout_s=30) is True
        assert time.monotonic() - t0 >= 0.4
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    fd2 = os.open(lock, os.O_CREAT | os.O_RDWR)
    fcntl.flock(fd2, fcntl.LOCK_SH)
    try:
        with pytest.raises(RuntimeError, match="終わらない"):
            workers.wait_for_stragglers(lock, timeout_s=0.3)
    finally:
        os.close(fd2)


def _guard_signals():
    """試験中の SIGTERM・SIGHUP を，（ハンドラが入っていなかったときに）セッションごと終わらせず，失敗にする関数に替える．戻り値は元のハンドラ."""

    def unexpected(signum, frame):
        raise AssertionError(f"{signal.Signals(signum).name} のハンドラが入っていない")

    return {s: signal.signal(s, unexpected) for s in (signal.SIGTERM, signal.SIGHUP)}, unexpected


def test_sigterm_and_sighup_become_keyboard_interrupt_and_the_old_handlers_come_back():
    original, unexpected = _guard_signals()
    try:
        with workers.interrupt_on_signals():
            for sig in (signal.SIGTERM, signal.SIGHUP):
                with pytest.raises(KeyboardInterrupt, match=sig.name):
                    signal.raise_signal(sig)
        assert {s: signal.getsignal(s) for s in original} == {s: unexpected for s in original}
    finally:
        for s, h in original.items():
            signal.signal(s, h)


def test_a_signal_that_is_ignored_stays_ignored_so_that_nohup_keeps_working():
    """``nohup`` は SIGHUP を無視にする．run のハンドラで上書きすると，端末を閉じたときに止まってしまう．"""
    original, _ = _guard_signals()
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with workers.interrupt_on_signals():
            assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN  # 無視のまま
            signal.raise_signal(signal.SIGHUP)  # 止まらない
            with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
                signal.raise_signal(signal.SIGTERM)  # 無視でない信号には入る
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        for s, h in original.items():
            signal.signal(s, h)


def test_a_sigterm_during_tiling_stops_the_run_like_ctrl_c_and_a_rerun_continues(pristine, full_run, tmp_path, monkeypatch):
    clean, _ = full_run
    world = clone_world(pristine, tmp_path, BATCH2)
    real_tile, state = render.tile_slide, {"n": 0}

    def terminated(job):
        state["n"] += 1
        if state["n"] == 2:
            os.kill(os.getpid(), signal.SIGTERM)  # 外から kill された
        return real_tile(job)

    original, unexpected = _guard_signals()
    try:
        monkeypatch.setattr(render, "tile_slide", terminated)
        assert run.main(world.args()) == 130
        assert signal.getsignal(signal.SIGTERM) is unexpected  # run のハンドラは外れて，元に戻っている
        log = (RunLayout.from_workspace(world.ws).logs / "run.log").read_text(encoding="utf-8")
        assert "中断した（SIGTERM）" in log
        monkeypatch.setattr(render, "tile_slide", real_tile)
        assert run.main(world.args()) == 0
        assert outputs_digest(world.ws.root) == outputs_digest(clean.ws.root)
    finally:
        for s, h in original.items():
            signal.signal(s, h)


def test_a_slide_that_keeps_crashing_the_worker_is_isolated_and_excluded(pristine, tmp_path, monkeypatch):
    world = clone_world(pristine, tmp_path, {**BATCH2, "tiling": {"workers": 2, "pool_retries": 0, "align": {"min_side": 500}}})
    crasher = world.ids[1]
    monkeypatch.setattr(render, "tile_slide", _crash_for(crasher))
    assert run.main(world.args(workers=2)) == 4  # tile_crashed は取り直せるかもしれない除外
    table = pd.read_parquet(RunLayout.from_workspace(world.ws).slides_parquet).set_index("slide_id")
    assert table.loc[crasher, "exclude_reason"] == "tile_crashed"
    assert (table.drop(index=crasher)["run_status"] == "tiled").all()


class _crash_for:
    """``tile_slide`` の代わり．指定したスライドだけワーカーを落とし，あとは本物に任せる．spawn で pickle できる（クラスのインスタンス）．"""

    def __init__(self, slide_id):
        self.slide_id = slide_id

    def __call__(self, job):
        import importlib

        if job.slide_id == self.slide_id:
            os._exit(1)
        return importlib.import_module("pathssl.data.tiles.render").tile_slide(job)  # ワーカーでは差し替えていない本物


# --- プールの異常（落ちる・止まる）--------------------------------------------------------


def _fake_tile_jobs(layout, n):
    """``_run_tile_jobs`` に流す偽のスライド（印と一時出力の場所だけが本物）．"""
    jobs = []
    for i in range(n):
        sid = f"{i:08x}-aaaa-4bbb-8ccc-{i:012x}"
        jobs.append(
            render.TileJob(
                slide_id=sid, slide_barcode=f"TCGA-XX-{i:04d}-01Z-00-DX1", batch=0, slide_path="", width=1, height=1, mpp0=0.5, mask_path="",
                mask_mpp=1.0, mask_size=None, selected_path="", out_dir=str(layout.work_slide(0, sid)), state_path=str(layout.slide_state(sid)),
                qc_thumb="", qc_classes="", misaligned_png="", tile=render.TileParams(), align=align.AlignParams(), codes=(),
            )
        )
    return jobs


def _tile_pipeline(pristine, tmp_path, n_jobs, **tiling_cfg):
    world = clone_world(pristine, tmp_path, {**BATCH2, "tiling": {"align": {"min_side": 500}, **tiling_cfg}})
    pipe, layout = make_pipeline(world)
    pipe.progress = RunProgress(None, mode="full", total_slides=n_jobs, start_done=0, total_bytes=1, prior_bytes=0, n_batches=1, batches_done=0, milestones=())
    return pipe, layout, _fake_tile_jobs(layout, n_jobs)


def _attempt_intervals(rec):
    """記録した（開始，終了）の時刻．終わりまで行った試行だけ."""
    out = []
    for start in Path(rec).glob("*.start"):
        end = start.with_suffix(".end")
        if end.exists():
            out.append((float(start.read_text()), float(end.read_text())))
    return sorted(out)


def _log_records():
    import logging

    class Records(logging.Handler):
        def __init__(self):
            super().__init__()
            self.records = []

        def emit(self, record):
            self.records.append(record)

    logger = logging.getLogger("pathssl.data")
    handler = Records()
    logger.addHandler(handler)
    return logger, handler


def test_run_jobs_delivers_the_results_that_finished_before_a_crash_and_names_the_jobs_in_flight():
    got = []
    #       (待つ秒，値，落ちるか)．ワーカーは 2 つ: 0 は直ぐ終わり，1 が 3 秒後に落ちる．2〜4 は長くかかる
    jobs = [(0.0, 0, False), (3.0, 1, True), (30.0, 2, False), (30.0, 3, False), (30.0, 4, False)]
    with pytest.raises(BrokenProcessPool) as e:
        workers.run_jobs(pool_jobs.sleep_then_crash_or_return, jobs, 2, lambda j, r: got.append(r), lambda j, e: None, poll_s=0.1, window=5)
    assert got == [0]  # 落ちる前に終わっていた仕事の結果は，例外より先に渡す
    assert e.value.in_flight == jobs[1:]  # 未完了の仕事（投入順）
    assert e.value.suspects == jobs[1:4]  # 実行中だった可能性があるのは，呼び出し口のキュー（ワーカー数 + 1）の分だけ


def test_run_jobs_logs_a_heartbeat_when_nothing_finishes_and_stops_a_job_that_exceeds_the_timeout(tmp_path):
    beats = []
    got = []
    workers.run_jobs(
        pool_jobs.sleep_and_return, [(2.5, 0), (2.5, 1)], 2, lambda j, r: got.append(r), lambda j, e: None, poll_s=0.1, heartbeat_s=0.5,
        on_heartbeat=lambda running: beats.append(running),
    )
    assert sorted(got) == [0, 1] and beats
    jobs_seen, ages = zip(*beats[0])
    assert set(jobs_seen) == {(2.5, 0), (2.5, 1)} and min(ages) >= 0.3
    # 時間（job_timeout_s）を超える仕事: プールを止めて JobTimeout．ワーカーも残らない
    rec = tmp_path / "rec"
    rec.mkdir()
    t0 = time.monotonic()
    with pytest.raises(workers.JobTimeout) as e:
        workers.run_jobs(pool_jobs.record_pid_and_sleep, [(str(rec), 120)], 1, lambda j, r: None, lambda j, e: None, force_pool=True, poll_s=0.1, job_timeout_s=4.0)
    assert time.monotonic() - t0 < 60 and e.value.timed_out == [(str(rec), 120)] and e.value.in_flight == [(str(rec), 120)]
    pids = [int(p.name.split("-")[1]) for p in rec.glob("worker-*")]
    deadline = time.monotonic() + 5
    while any(_alive(p) for p in pids) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(pids) == 1 and not _alive(pids[0])


def test_after_the_retry_budget_only_the_suspects_are_isolated_and_the_rest_runs_in_parallel(pristine, tmp_path, monkeypatch):
    """1 つのスライドがワーカーを落とす．以前は，やり直しが尽きると残り全部を 1 枚ずつ処理していた（1 枚の異常で数時間）．今は，疑わしい
    スライド（落ちたとき実行中だった可能性のあるもの）だけを 1 枚ずつ分け，残りは並列のまま進める．"""
    pipe, layout, jobs = _tile_pipeline(pristine, tmp_path, 7, workers=2, pool_retries=0)
    rec = tmp_path / "rec"
    rec.mkdir()
    ids = [j.slide_id for j in jobs]
    crasher = ids[0]
    monkeypatch.setattr(render, "tile_slide", pool_jobs.FakeTile(str(rec), crash_ids={crasher}, seconds=1.5))
    calls = []
    real_run_jobs = workers.run_jobs

    def recording(fn, job_list, workers, *a, **kw):
        calls.append((workers, [j.slide_id for j in job_list]))
        return real_run_jobs(fn, job_list, workers, *a, **kw)

    monkeypatch.setattr(workers, "run_jobs", recording)
    pipe._run_tile_jobs(jobs)
    marks = {sid: slide_mark(layout, sid) for sid in ids}
    assert marks[crasher]["reason"] == "tile_crashed" and all(m["status"] == "tiled" for sid, m in marks.items() if sid != crasher)
    # 呼び出し: 最初の並列 → 疑わしいスライド（ワーカー 2 + 1 枚まで）を 1 枚ずつ → 残りを並列
    assert calls[0] == (2, ids)
    isolated = [c for c in calls if c[0] == 1]
    assert 1 <= len(isolated) <= 3 and all(len(c[1]) == 1 for c in isolated) and crasher in [c[1][0] for c in isolated]
    last = calls[-1]
    assert last[0] == 2 and len(last[1]) >= 3 and not set(last[1]) & {c[1][0] for c in isolated}  # 残りは並列のまま
    # 並列のまま進めた残りは，時間が重なっている（全部を 1 枚ずつ処理する以前のやり方では，重ならない）
    iv = _attempt_intervals(rec)
    assert any(a[1] > b[0] for a, b in zip(iv, iv[1:]))
    # 進捗は，どのスライドも 1 度ずつ数えている
    snap = pipe.progress.slides.snapshot()
    assert snap["done"] == 7 and snap["failed"] == 1


def test_a_slide_that_exceeds_the_time_limit_is_excluded_as_tile_timeout_and_the_others_continue(pristine, tmp_path, monkeypatch):
    monkeypatch.setattr(workers, "POOL_POLL_S", 0.2)
    monkeypatch.setattr(workers, "HEARTBEAT_S", 1.0)
    pipe, layout, jobs = _tile_pipeline(pristine, tmp_path, 4, workers=2, job_timeout_s=4)
    rec = tmp_path / "rec"
    rec.mkdir()
    hung = jobs[1].slide_id
    monkeypatch.setattr(render, "tile_slide", pool_jobs.FakeTile(str(rec), hang_ids={hung}, seconds=0.3))
    logger, handler = _log_records()
    try:
        pipe._run_tile_jobs(jobs)
    finally:
        logger.removeHandler(handler)
    marks = {j.slide_id: slide_mark(layout, j.slide_id) for j in jobs}
    assert marks[hung]["status"] == "excluded" and marks[hung]["reason"] == "tile_timeout" and "4 秒" in marks[hung]["error"]
    assert all(m["status"] == "tiled" for sid, m in marks.items() if sid != hung)
    assert "tile_timeout" in RETRYABLE_REASONS
    messages = [r.getMessage() for r in handler.records]
    assert any("1 枚も終わっていない" in m and "TCGA-XX-0001-01Z-00-DX1" in m for m in messages)  # 止まっているスライドが見える
    snap = pipe.progress.slides.snapshot()
    assert snap["done"] == 4 and snap["failed"] == 1


# --- 一時出力が消えたとき ---------------------------------------------------------------


def test_a_deleted_temporary_output_is_tiled_again_instead_of_leaving_the_run_stuck_in_the_merge(pristine, full_run, tmp_path, monkeypatch):
    """バッチ 0 をタイル化した直後に落ち，そのあいだに（ほかの作業などで）スライド 1 枚の一時出力が消える．以前は，再実行のたびに
    シャードを書く段階が消えた一時出力を読んで失敗し，``tiled`` の印を手で消すまで進めなかった．"""
    clean, _ = full_run
    world = clone_world(pristine, tmp_path, BATCH2)
    real_merge = runner.Pipeline.merge_batch
    monkeypatch.setattr(runner.Pipeline, "merge_batch", lambda self, b: (_ for _ in ()).throw(RuntimeError("simulated crash")))
    assert run.main(world.args()) == 1
    layout = RunLayout.from_workspace(world.ws)
    assert read_json(layout.batch_mark(0, "tiled")) and not read_json(layout.batch_mark(0, "sharded"))
    victim = Batch.from_json(json.loads(layout.batch_plan.read_text())["batches"][0]).slide_ids[0]
    shutil.rmtree(layout.work_slide(0, victim))
    monkeypatch.setattr(runner.Pipeline, "merge_batch", real_merge)
    assert run.main(world.args()) == 0
    log = (layout.logs / "run.log").read_text(encoding="utf-8")
    assert "一時出力" in log and "が消えているスライドが 1 枚ある" in log
    assert outputs_digest(world.ws.root) == outputs_digest(clean.ws.root)  # 消えたスライドのタイルも，普通の run と同じシャードに入っている
    tiles = pd.concat([pd.read_parquet(p) for p in (world.ws.root / "tiles").rglob("*.parquet")])
    assert victim in set(tiles["slide_id"])


def test_merge_names_the_slides_whose_temporary_output_is_missing_and_tile_batch_redoes_only_those(pristine, tmp_path):
    world = clone_world(pristine, tmp_path, BATCH2)
    pipe, layout = make_pipeline(world)
    pipe.progress = RunProgress(None, mode="full", total_slides=6, start_done=0, total_bytes=1, prior_bytes=0, n_batches=3, batches_done=0, milestones=())
    b0 = pipe.batches[0]
    pipe.download_batch(b0)
    pipe.tile_batch(b0)
    victim, keeper = b0.slide_ids
    shutil.rmtree(layout.work_slide(0, victim))
    with pytest.raises(RuntimeError, match=victim) as e:
        pipe.merge_batch(b0)
    assert "再実行" in str(e.value) and keeper not in str(e.value)
    before = (layout.work_slide(0, keeper) / "tiles.parquet").stat().st_mtime_ns
    pipe.tile_batch(b0)  # 一時出力のないスライドの印は消して，そのスライドだけタイル化し直す
    assert (layout.work_slide(0, victim) / "tiles.parquet").is_file() and (layout.work_slide(0, keeper) / "tiles.parquet").stat().st_mtime_ns == before
    assert pipe.merge_batch(b0)["tiles"] > 0


# --- タイル化・位置合わせの設定の固定 ----------------------------------------------------------


def test_marks_and_the_slide_table_record_the_recipe_and_versions(full_run):
    world, _ = full_run
    layout = RunLayout.from_workspace(world.ws)
    saved = json.loads(layout.batch_plan.read_text())
    assert saved["recipe_sha256"] == render.recipe_sha256(saved["recipe"]) and len(saved["recipe_history"]) == 1
    assert saved["recipe"]["tile"] == {"size": 392, "quality": 90, "subsampling": "4:2:0", "level_slack": 1.0, "max_failed_frac": 0.02}
    assert saved["recipe"]["align"]["iou_min"] == 0.5 and saved["recipe"]["align"]["geometry"] == "patch_grid"
    assert not set(render.RECALL_RECIPE_KEYS) & set(saved["recipe"]["align"])  # recall の規則が無効なら，recipe に載らない（規則を足す前と同じ）
    assert set(saved["versions"]) == {"openslide", "openslide_python", "pillow"} and saved["versions"] == tool_versions()
    for b in range(3):
        for stage in ("tiled", "sharded"):
            m = read_json(layout.batch_mark(b, stage))
            assert (m["recipe_sha256"], m["recipe"], m["versions"]) == (saved["recipe_sha256"], saved["recipe"], saved["versions"])
    for sid in world.ids:
        mark = read_json(layout.slide_state(sid))
        assert mark["recipe"] == saved["recipe"] and mark["recipe_sha256"] == saved["recipe_sha256"]
    assert set(pd.read_parquet(layout.slides_parquet)["recipe_sha256"]) == {saved["recipe_sha256"]}
    assert "タイル化・位置合わせの設定（sha256 " in (layout.logs / "run.log").read_text(encoding="utf-8")


def test_changing_the_jpeg_quality_after_a_batch_is_refused_and_names_the_setting(pristine, tmp_path):
    world = clone_world(pristine, tmp_path, BATCH2)
    layout = RunLayout.from_workspace(world.ws)
    assert run.main(world.args(max_batches=1)) == 0
    make_config(tmp_path, {**BATCH2, "tiles": {"jpeg_quality": 85}})  # 設定のファイルを書き換える
    assert run.main(world.args()) == 2
    log = (layout.logs / "run.log").read_text(encoding="utf-8")
    assert "tile.quality（tiles.jpeg_quality）: 90 → 85" in log and "--allow-recipe-change" in log
    assert not read_json(layout.batch_mark(1, "downloaded"))  # 続きは進めていない
    assert run.main(world.args(dry_run=True)) == 2  # 計画の表示も同じ
    make_config(tmp_path, BATCH2)  # 元に戻せば続けられる
    assert run.main(world.args()) == 0


def test_an_allowed_recipe_change_is_recorded_so_that_a_mixed_dataset_can_be_told_apart(pristine, tmp_path):
    world = clone_world(pristine, tmp_path, BATCH2)
    layout = RunLayout.from_workspace(world.ws)
    assert run.main(world.args(max_batches=1)) == 0
    before = json.loads(layout.batch_plan.read_text())
    make_config(tmp_path, {**BATCH2, "tiles": {"jpeg_quality": 85}})
    ns = world.args()
    ns.allow_recipe_change = True
    assert run.main(ns) == 0
    saved = json.loads(layout.batch_plan.read_text())
    assert saved["recipe"]["tile"]["quality"] == 85 and saved["recipe_sha256"] != before["recipe_sha256"]
    assert [h["recipe"]["tile"]["quality"] for h in saved["recipe_history"]] == [90, 85]
    log = (layout.logs / "run.log").read_text(encoding="utf-8")
    assert "--allow-recipe-change なので続ける" in log
    # バッチごとの印と，スライドの表で，どの設定で処理したかが分かる
    assert read_json(layout.batch_mark(0, "tiled"))["recipe_sha256"] == before["recipe_sha256"]
    assert read_json(layout.batch_mark(1, "tiled"))["recipe_sha256"] == saved["recipe_sha256"]
    table = pd.read_parquet(layout.slides_parquet).set_index("slide_id")
    batch_of = {sid: i for i, b in enumerate(saved["batches"]) for sid in b["slides"]}
    for sid, row in table.iterrows():
        assert row["recipe_sha256"] == (before["recipe_sha256"] if batch_of[sid] == 0 else saved["recipe_sha256"])
    # 実際に JPEG の品質が変わっている（量子化表の先頭: 品質 90 は 3，85 は 5）
    tiles = pd.concat([pd.read_parquet(p) for p in sorted((world.ws.root / "tiles").rglob("b00*.parquet"))])
    first = {}
    for b in (0, 1):
        row = tiles[tiles["slide_id"].isin(saved["batches"][b]["slides"])].iloc[0]
        shard = world.ws.root / "shards" / row["split"] / row["magcode"] / row["shard"]
        first[b] = Image.open(io.BytesIO(next(v for k, v in wds_keys(shard) if k == row["key"]))).quantization[0][0]
    assert first == {0: 3, 1: 5}


def test_a_batch_plan_without_a_recipe_adopts_the_current_one_and_a_library_version_change_only_warns(pristine, tmp_path, monkeypatch):
    world = clone_world(pristine, tmp_path, BATCH2)
    layout = RunLayout.from_workspace(world.ws)
    assert run.main(world.args(max_batches=1)) == 0
    doc = json.loads(layout.batch_plan.read_text())
    for key in ("recipe", "recipe_sha256", "versions", "recipe_history"):  # この版より前に作った計画
        doc.pop(key)
    layout.batch_plan.write_text(json.dumps(doc))
    monkeypatch.setattr(batches_module, "tool_versions", lambda: {"openslide": "9.9", "openslide_python": "9.9", "pillow": "9.9"})
    monkeypatch.setattr(runner, "tool_versions", lambda: {"openslide": "9.9", "openslide_python": "9.9", "pillow": "9.9"})
    assert run.main(world.args(max_batches=1)) == 0
    saved = json.loads(layout.batch_plan.read_text())
    assert saved["recipe"]["tile"]["quality"] == 90 and saved["versions"]["pillow"] == "9.9" and len(saved["recipe_history"]) == 1
    assert "recipe の記録がない" in (layout.logs / "run.log").read_text(encoding="utf-8")
    monkeypatch.setattr(batches_module, "tool_versions", lambda: {"openslide": "8.8", "openslide_python": "9.9", "pillow": "9.9"})
    monkeypatch.setattr(runner, "tool_versions", lambda: {"openslide": "8.8", "openslide_python": "9.9", "pillow": "9.9"})
    assert run.main(world.args()) == 0  # 版の違いは警告だけ
    assert "ライブラリの版が違う" in (layout.logs / "run.log").read_text(encoding="utf-8")


def test_recipe_changes_names_every_changed_key_with_its_setting(tmp_path):
    settings = RunSettings.from_config(make_config(tmp_path))
    old = settings.recipe()
    new = json.loads(json.dumps(old))
    new["tile"]["quality"], new["align"]["iou_min"], new["align"]["precision_min"] = 85, 0.6, 0.85
    assert recipe_changes(old, old) == []
    assert recipe_changes(old, new) == [
        "align.iou_min（tiling.mask_iou_min）: 0.5 → 0.6",
        "align.precision_min（tiling.mask_precision_min）: None → 0.85",
        "tile.quality（tiles.jpeg_quality）: 90 → 85",
    ]


def test_enabling_the_recall_rule_changes_the_recipe_and_names_its_settings(tmp_path):
    off = RunSettings.from_config(make_config(tmp_path / "a")).recipe()
    on = RunSettings.from_config(make_config(tmp_path / "b", {"tiling": {"align": {"recall_min": 0.95}}})).recipe()
    assert recipe_changes(off, on) == [
        "align.recall_max_mask_frac（tiling.align.recall_max_mask_frac）: - → 0.8",
        "align.recall_min（tiling.align.recall_min）: - → 0.95",
        "align.recall_precision_floor（tiling.align.recall_precision_floor）: - → 0.03",
    ]
    assert render.recipe_sha256(on) != render.recipe_sha256(off) and recipe_changes(on, off)[1] == "align.recall_min（tiling.align.recall_min）: 0.95 → -"


# --- 取得の障害（ネットワークや取得元）---------------------------------------------------------

# 取得の取り直しは 2 回まで（待ちは 0.05 秒），1 ファイルの試行は 2 回
OUTAGE_CFG = {
    **BATCH2,
    "download": {"tries": 2, "timeout_s": 10, "guard_poll_s": 0.05, "slide_passes": 2, "pass_wait_s": [0.05], "max_failed_frac": 0.05},
}


def _instance_paths(world, slide_ids=None):
    inst = pd.read_parquet(world.ws.idc_instances_parquet)
    inst = inst if slide_ids is None else inst[inst["slide_id"].isin(slide_ids)]
    return ["/" + u.split("/", 3)[3] for u in inst["url"]]


def _hits(server, paths):
    """サーバーは試験のあいだ共有なので，要求の数は試験の前からの増分で見る．"""
    base = {p: server.n(p) for p in paths}
    return lambda p: server.n(p) - base[p]


def test_an_outage_on_the_first_pass_is_retried_and_the_slides_end_up_tiled(pristine, server, tmp_path):
    """最初の試行（1 ファイル 2 回）はすべて 503，その後は 200．以前は，その間に当たったスライドが全部 download_failed で除外された．"""
    world = clone_world(pristine, tmp_path, OUTAGE_CFG)
    paths = _instance_paths(world)
    hits = _hits(server, paths)
    for p in paths:
        server.fail[p] = 2
    try:
        assert run.main(world.args()) == 0
    finally:
        for p in paths:
            server.fail.pop(p, None)
    layout = RunLayout.from_workspace(world.ws)
    table = pd.read_parquet(layout.slides_parquet)
    assert set(table["run_status"]) == {"tiled"} and (table["exclude_reason"] == "").all()
    assert all(hits(p) == 3 for p in paths)  # 失敗 2 回 + 取り直しで成功 1 回
    prog = json.loads((layout.logs / "progress.json").read_text())
    assert prog["slides"]["done"] == 6 and prog["slides"]["failed"] == 0 and prog["excluded_this_run"] == {}  # 取り直して直った分を二重に数えない
    log = (layout.logs / "run.log").read_text(encoding="utf-8")
    assert "取り直す（1/2 回目）" in log and "MILESTONE 100%" in log
    done = read_json(layout.batch_mark(0, "downloaded"))
    assert done["retry_passes"] == 1 and done["failed"] == [] and done["retried_slides"] == 2


def test_an_outage_that_outlasts_the_retries_stops_the_run_and_does_not_mark_the_batch_downloaded(pristine, server, tmp_path):
    world = clone_world(pristine, tmp_path, OUTAGE_CFG)
    paths = _instance_paths(world)
    hits = _hits(server, paths)
    for p in paths:
        server.fail[p] = 10**9  # ずっと 503
    layout = RunLayout.from_workspace(world.ws)
    try:
        assert run.main(world.args()) == 1  # 以前は，全スライドを除外して終了コード 0 まで進んだ
        assert not read_json(layout.batch_mark(0, "downloaded")) and not (layout.shards).exists()
        log = (layout.logs / "run.log").read_text(encoding="utf-8")
        assert "通信の失敗などで終わらない" in log and "DownloadOutage" in log and "MILESTONE" not in log
        b0, rest = json.loads(layout.batch_plan.read_text())["batches"][0]["slides"], world.ids
        assert all(hits(p) == 6 for p in _instance_paths(world, b0))  # 1 ファイル 2 回 × 3 回の試行
        assert all(hits(p) == 0 for p in _instance_paths(world, [s for s in rest if s not in b0]))  # 後のバッチは取りに行かない
    finally:
        for p in paths:
            server.fail.pop(p, None)
    # 直ったら再実行で続きから．失敗の印は取り直される
    assert run.main(world.args()) == 0
    table = pd.read_parquet(layout.slides_parquet)
    assert set(table["run_status"]) == {"tiled"}


def test_a_few_slides_that_still_fail_do_not_stop_the_batch_but_a_missing_object_is_not_retried(pristine, server, tmp_path):
    """404 のような取り直しても無駄な失敗は，取り直さず，バッチの失敗の割合にも数えない．"""
    world = clone_world(pristine, tmp_path, OUTAGE_CFG)
    bad = world.ids[1]
    path = _instance_paths(world, [bad])[0]
    hits = _hits(server, [path])
    saved = server.files.pop(path)
    try:
        assert run.main(world.args()) == 4  # 取り直せるかもしれない除外が残っている
        assert hits(path) == 1  # 404 は 1 度だけ
    finally:
        server.files[path] = saved
    layout = RunLayout.from_workspace(world.ws)
    table = pd.read_parquet(layout.slides_parquet).set_index("slide_id")
    assert table.loc[bad, "exclude_reason"] == "download_failed" and (table.drop(index=bad)["run_status"] == "tiled").all()
    assert read_json(layout.batch_mark(0, "downloaded"))["retry_passes"] == 0


def test_run_ends_with_a_distinct_exit_code_and_the_retry_command_while_retryable_exclusions_remain(pristine, server, tmp_path):
    world = clone_world(pristine, tmp_path, OUTAGE_CFG)
    bad = world.ids[1]
    path = _instance_paths(world, [bad])[0]
    saved = server.files.pop(path)
    try:
        assert run.main(world.args()) == 4
    finally:
        server.files[path] = saved
    log = (RunLayout.from_workspace(world.ws).logs / "run.log").read_text(encoding="utf-8")
    assert "取り直せるかもしれない除外が残っている: {'download_failed': 1}" in log
    command = f"python -m pathssl.data run --work-dir {world.ws.root} --masks-dir {world.ws.masks_dir} --config {world.recipe} --retry-failed"
    assert command in log
    assert run.main(world.args(retry_failed=True)) == 0  # 取り直して直ったので，除外は残らない
    assert run.main(world.args()) == 0


def test_retry_command_quotes_and_names_the_pilot():
    import argparse

    ns = argparse.Namespace(work_dir=Path("/w d"), masks_dir=None, config=[Path("a.yaml")], pilot=40)
    assert run.retry_command(ns) == "python -m pathssl.data run --work-dir '/w d' --config a.yaml --pilot 40 --retry-failed"


def test_retry_command_is_written_with_the_launched_name(monkeypatch):
    import argparse

    monkeypatch.setattr(sys, "argv", ["/env/bin/pathssl-data", "run", "--work-dir", "/w"])
    ns = argparse.Namespace(work_dir=Path("/w"), masks_dir=None, config=None, pilot=None)
    assert run.retry_command(ns) == "pathssl-data run --work-dir /w --retry-failed"


# --- 表と報告に，この計算機のパスを載せない -----------------------------------------------------


def test_run_errors_in_the_slide_table_and_the_report_do_not_contain_local_paths(pristine, tmp_path):
    """マスクが読めないスライドのエラー文（FileNotFoundError ...）には，マスクの置き場の絶対パスが入る．表・報告・公開先には載せない．"""
    from pathssl.data.commands import publish
    from pathssl.data.reporting import report

    world = clone_world(pristine, tmp_path, BATCH2)
    victim = world.ids[2]
    (world.ws.masks_dir / world.manifest.set_index("slide_id").loc[victim, "mask_file"]).unlink()
    assert run.main(world.args()) == 0
    layout = RunLayout.from_workspace(world.ws)
    mark = read_json(layout.slide_state(victim))
    assert mark["reason"] == "mask_unreadable" and str(world.ws.masks_dir) in mark["error"]  # 印には本物のパスが残る（公開しない）
    table = pd.read_parquet(layout.slides_parquet).set_index("slide_id")
    error = table.loc[victim, "run_error"]
    assert "FileNotFoundError" in error and "<masks-dir>/" in error and str(world.ws.root) not in error and str(world.ws.masks_dir) not in error
    report.build_report(world.ws, layout, "pub")
    text = (layout.reports / "pub" / "report.md").read_text(encoding="utf-8")
    assert "mask_unreadable" in text and "<masks-dir>/" in text and str(world.ws.root) not in text
    dest = tmp_path / "out"
    assert publish.main(world.args(publish_dir=dest, report=["pub"], max_file_mb=200.0, dry_run=False, pilot=False)) == 0
    for p in dest.rglob("*"):
        if p.is_file() and p.suffix in (".md", ".csv", ".json", ".txt"):
            assert str(world.ws.root) not in p.read_text(encoding="utf-8"), p


def test_redaction_replaces_the_masks_dir_first_and_leaves_other_paths_alone(tmp_path):
    work = tmp_path / "work"
    masks = work / "grandqc"  # マスクの置き場が作業ディレクトリの中にある
    ws = type("Ws", (), {"masks_dir": masks})()
    pairs = redaction_pairs(ws, RunLayout(base=work, root=work))
    assert pairs == [(str(masks), "<masks-dir>"), (str(work), "<work-dir>")]
    text = f"FileNotFoundError: [Errno 2] No such file or directory: '{masks}/BRCA/a.png' and '{work}/raw/b000/x.dcm'; {work}2/other; {work}.bak"
    expected = f"FileNotFoundError: [Errno 2] No such file or directory: '<masks-dir>/BRCA/a.png' and '<work-dir>/raw/b000/x.dcm'; {work}2/other; {work}.bak"
    assert redact_paths(text, pairs) == expected  # 名前の続くパス（work2，work.bak）は別のパスなので置き換えない
    assert redact_paths(f"no space left on {work}. see {masks}.", pairs) == "no space left on <work-dir>. see <masks-dir>."  # 文末の「.」
    assert redact_paths("no path here", pairs) == "no path here"


def test_an_existing_slide_table_with_local_paths_is_redacted_when_the_report_reads_it(pristine, tmp_path):
    from pathssl.data.reporting import report

    world = clone_world(pristine, tmp_path, BATCH2)
    layout = RunLayout.from_workspace(world.ws)
    table = runner.build_slides_table(world.manifest, layout, None, ["m050", "m100"])
    table.loc[0, "run_error"] = f"OSError: boom: '{world.ws.root}/raw/x'"  # 置き換える前のパスを含む表
    layout.slides_parquet.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(layout.slides_parquet)
    assert report.load_slides_table(world.ws, layout).loc[0, "run_error"] == "OSError: boom: '<work-dir>/raw/x'"


# --- GDC ----------------------------------------------------------------------------


def test_the_gdc_batch_waits_for_gdc_download_then_is_processed(tmp_path):
    from pathssl.data.commands import gdc_download
    from tests.data.support.rangeserver import RangeServer

    with RangeServer({}) as srv:
        ds = build_dataset(tmp_path / "ds", srv, n_slides=3, source="gdc", overrides={"gdc": {"api_url": srv.url(""), "download": {"chunk_bytes": 500_000}}})
        world = clone_world(ds, tmp_path / "w", {"gdc": {"api_url": srv.url(""), "download": {"chunk_bytes": 500_000, "connections": 4}}})
        assert run.main(world.args()) == 3  # SVS が未取得
        layout = RunLayout.from_workspace(world.ws)
        assert not read_json(layout.batch_mark(0, "downloaded")) and not (layout.shards).exists()
        assert gdc_download.main(world.args()) == 0
        assert layout.gdc_slide(ds.ids[0], f"TCGA-XX-0000-01Z-00-DX1.{ds.ids[0].upper()}.svs").exists()
        assert run.main(world.args()) == 0
    table = pd.read_parquet(layout.slides_parquet)
    assert set(table["run_status"]) == {"tiled"} and set(table["source"]) == {"gdc"}
    assert not (layout.gdc / ds.ids[0]).exists()  # 処理が済むと消える
    assert len(list((world.ws.root / "tiles").rglob("*.parquet"))) >= 2


# --- スライドの表 ---------------------------------------------------------------------


def test_slide_table_keeps_manifest_reasons_and_marks_pending_and_not_run(pristine, tmp_path):
    world = clone_world(pristine, tmp_path, BATCH2)
    layout = RunLayout.from_workspace(world.ws)
    manifest = world.manifest.copy()
    manifest.loc[0, ["included", "exclude_reason"]] = [False, "no_mask"]
    df = runner.build_slides_table(manifest, layout, None, ["m050", "m100"])
    assert df.loc[0, "run_status"] == "not_run" and df.loc[0, "exclude_reason"] == "no_mask" and not df.loc[0, "included"]
    assert (df.loc[1:, "run_status"] == "pending").all() and df.loc[1:, "included"].all()
    assert df["align_iou"].isna().all() and df["n_written_m050"].isna().all() and "n_written_m100" in df.columns


def test_slide_table_derives_the_align_rule_of_a_mark_made_before_rules_were_recorded(tmp_path):
    """規則を記録する前に処理したスライドの ``align_rule`` は，印の recipe の設定と指標から求める（空にしない）．求められなければ空．"""
    layout = RunLayout(base=tmp_path, root=tmp_path)
    old = render.recipe_of(render.TileParams(), align.AlignParams(precision_min=0.85))
    on = render.recipe_of(render.TileParams(), align.AlignParams(precision_min=0.85, recall_min=0.95))
    base = {"iou": 0.9, "precision": 0.95, "recall": 0.99, "mask_frac": 0.5}
    marks = {
        "recorded": {"status": "tiled", "recipe": on, "align": {**base, "iou": 0.2, "precision": 0.2, "rule": "recall"}},
        "old-iou": {"status": "tiled", "recipe": old, "align": base},
        "old-precision": {"status": "tiled", "recipe": old, "align": {**base, "iou": 0.2}},
        "old-no-recipe": {"status": "tiled", "align": base},
        "excluded": {"status": "excluded", "reason": "mask_misaligned", "recipe": old, "align": {**base, "iou": 0.2, "precision": 0.2}},
    }
    (tmp_path / "state" / "slides").mkdir(parents=True)
    for sid, m in marks.items():
        write_mark(layout.slide_state(sid), {"slide_id": sid, **m})
    manifest = pd.DataFrame({"slide_id": [*marks, "pending"], "included": True, "exclude_reason": ""})
    table = runner.build_slides_table(manifest, layout, None, ["m050"]).set_index("slide_id")
    assert table["align_rule"].to_dict() == {
        "recorded": "recall", "old-iou": "iou", "old-precision": "precision", "old-no-recipe": "", "excluded": "", "pending": "",
    }
    assert table.loc["excluded", "exclude_reason"] == "mask_misaligned" and table.loc["old-precision", "exclude_reason"] == ""


def test_settings_read_and_validate_the_recall_rule(tmp_path):
    default = RunSettings.from_config(make_config(tmp_path / "a"))
    assert default.align.recall_min is None and default.align.recall_precision_floor == 0.03 and default.align.recall_max_mask_frac == 0.8
    on = RunSettings.from_config(
        make_config(tmp_path / "b", {"tiling": {"align": {"recall_min": 0.9, "recall_precision_floor": 0.05, "recall_max_mask_frac": 0.6}}})
    )
    assert (on.align.recall_min, on.align.recall_precision_floor, on.align.recall_max_mask_frac) == (0.9, 0.05, 0.6)
    assert {k: v for k, v in on.recipe()["align"].items() if k.startswith("recall")} == {"recall_min": 0.9, "recall_precision_floor": 0.05, "recall_max_mask_frac": 0.6}
    for bad in (
        {"recall_min": 0}, {"recall_min": 1.5}, {"recall_min": -0.1}, {"recall_precision_floor": -0.1}, {"recall_precision_floor": 1.5},
        {"recall_precision_floor": None}, {"recall_max_mask_frac": 0}, {"recall_max_mask_frac": 1.2}, {"recall_max_mask_frac": None}, {"recall_max_mask_frac": "x"},
    ):
        with pytest.raises(ValueError, match=f"tiling.align.{next(iter(bad))}"):
            RunSettings.from_config(make_config(tmp_path / "c", {"tiling": {"align": bad}}))
    # 値の境界: 0 の下限・1 の上限は有効
    edge = RunSettings.from_config(make_config(tmp_path / "d", {"tiling": {"align": {"recall_min": 1.0, "recall_precision_floor": 0.0, "recall_max_mask_frac": 1.0}}}))
    assert (edge.align.recall_min, edge.align.recall_precision_floor, edge.align.recall_max_mask_frac) == (1.0, 0.0, 1.0)


def test_align_params_from_config_is_what_run_settings_use(tmp_path):
    cfg = make_config(tmp_path / "a", {"tiling": {"mask_iou_min": 0.6, "mask_precision_min": 0.85, "align": {"recall_min": 0.9, "variants": ["sat", "hue"]}}})
    assert align_params_from_config(cfg) == RunSettings.from_config(cfg).align
    assert align_params_from_config(cfg).iou_min == 0.6 and align_params_from_config(cfg).recall_min == 0.9
    with pytest.raises(ValueError, match="tiling.align.recall_precision_floor は数値"):
        align_params_from_config(make_config(tmp_path / "b", {"tiling": {"align": {"recall_precision_floor": None}}}))


def test_recipe_turns_on_the_alignment_rescue_rules():
    """既定のレシピは，学習のデータを作ったときの値で位置合わせの救済の規則を入れる．"""
    recipe = yaml.safe_load(config.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    assert recipe["tiling"]["mask_precision_min"] == 0.85 and recipe["tiling"]["align"]["recall_min"] == 0.95


def test_settings_read_the_tiling_options_from_the_config(tmp_path):
    default = RunSettings.from_config(make_config(tmp_path / "a"))
    assert default.align.iou_min == 0.5 and default.align.precision_min is None and default.tile.level_slack == 1.0 and default.align.geometry == "patch_grid"
    custom = RunSettings.from_config(
        make_config(tmp_path / "b", {"tiling": {"mask_iou_min": 0.6, "mask_precision_min": 0.85}, "tiles": {"level_slack": 1.02}, "masks": {"geometry": "nominal"}})
    )
    assert custom.align.iou_min == 0.6 and custom.align.precision_min == 0.85 and custom.tile.level_slack == 1.02 and custom.align.geometry == "nominal"
    assert default.align.variants == ("sat", "hue", "loose") and default.align.pen_free is True
    literal = RunSettings.from_config(make_config(tmp_path / "c", {"tiling": {"align": {"variants": ["sat"], "pen_free": False}}}))
    assert literal.align.variants == ("sat",) and literal.align.pen_free is False
    for bad in ([], ["bogus"], ["sat", "bogus"]):
        with pytest.raises(ValueError, match="tiling.align.variants"):
            RunSettings.from_config(make_config(tmp_path / "d", {"tiling": {"align": {"variants": bad}}}))
    assert default.codes == (("m025", 0.25), ("m050", 0.5), ("m100", 1.0), ("m200", 2.0)) and default.fstrim_cmd == ""
    assert default.job_timeout_s == 3600.0  # 1 枚の処理の時間切れ
    for off in (None, 0):
        assert RunSettings.from_config(make_config(tmp_path / f"t{off}", {"tiling": {"job_timeout_s": off}})).job_timeout_s is None


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_run_progress_snapshot_rates_eta_and_milestones(tmp_path, caplog):
    import logging

    clock = _Clock()
    logger = logging.getLogger("test-run-progress")
    logger.propagate = True
    path = tmp_path / "progress.json"
    pg = RunProgress(
        path, mode="full", total_slides=10, start_done=2, total_bytes=1000, prior_bytes=200, n_batches=4, batches_done=1, milestones=(25, 50, 75, 100),
        log=logger, write_every_s=0, clock=clock,
    )
    with caplog.at_level(logging.INFO, logger="test-run-progress"):
        clock.t = 10.0
        pg.download_chunk(300)
        pg.set_stage("tile", 2)
        pg.set_download(3)
        for _ in range(3):
            pg.slide_done(n_tiles=100, tile_seconds=2.0)
        pg.slide_done(reason="mask_misaligned")
    marks = [r.getMessage().split()[1] for r in caplog.records if r.getMessage().startswith("MILESTONE")]
    assert marks == ["25%", "50%"]  # 2/10（20%）から 6/10 まで．75% はまだ
    snap = pg.snapshot()
    assert snap["slides"]["done"] == 6 and snap["slides"]["failed"] == 1 and snap["slides"]["total"] == 10 and snap["slides"]["fraction"] == 0.6
    assert snap["slides"]["rate_per_s"] == pytest.approx(0.4)  # この実行の 4 枚を 10 秒で
    assert snap["download"]["bytes_done"] == 500 and snap["download"]["bytes_per_s"] == pytest.approx(30.0)
    assert snap["download"]["eta_s"] == pytest.approx(500 / 30.0, abs=0.1)
    assert snap["tiles"] == {"written_this_run": 300, "per_worker_s": 50.0}
    assert snap["batches"] == {"total": 4, "done": 1, "stage": "tile", "current": 2, "downloading": 3}
    assert snap["excluded_this_run"] == {"mask_misaligned": 1} and snap["eta_s"] == max(snap["download"]["eta_s"], snap["slides"]["eta_s"])
    on_disk = json.loads(path.read_text())
    assert on_disk["slides"]["done"] == 6 and on_disk["mode"] == "full"
    pg.batch_finished()
    assert json.loads(path.read_text())["batches"]["done"] == 2
