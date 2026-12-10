"""plan: 既にある計画を別の集合の実行で壊さないこと（上書きを断る），対象から外れたスライドの選択ファイルの掃除．"""

import json

import pandas as pd
import pytest

from pathssl.data.tiles import plan
from tests.data.support.plan_world import World


@pytest.fixture()
def world(tmp_path):
    return World(tmp_path)


def snapshot(ws):
    sel = {p.name: p.read_bytes() for p in (ws.plan / "selected").glob("*.parquet")}
    return (ws.plan / "caps.json").read_bytes(), (ws.plan / "summary.parquet").read_bytes(), sel


def test_a_run_for_another_set_does_not_overwrite_the_plan(world):
    ws = world.workspace()
    world.run(ws, workers=1)
    before = snapshot(ws)

    with pytest.raises(SystemExit) as e:
        world.run(ws, workers=1, projects=["TCGA-BB"])  # プロジェクトを絞った試運転
    assert "--force" in str(e.value) and "別の --work-dir" in str(e.value)
    with pytest.raises(SystemExit):
        world.run(ws, workers=1, limit=4)  # 先頭から数枚だけ
    assert snapshot(ws) == before  # 何も書き換えていない

    # 同じ集合なら何度でも
    world.run(ws, workers=1)
    world.run(ws, workers=1, scan=False)
    assert json.loads((ws.plan / "caps.json").read_text())["projects"] == ["TCGA-AA", "TCGA-BB"]

    # --force なら上書きする
    world.run(ws, workers=1, projects=["TCGA-BB"], force=True)
    assert json.loads((ws.plan / "caps.json").read_text())["projects"] == ["TCGA-BB"]


def test_the_first_run_for_a_subset_is_not_refused(world):
    ws = world.workspace()
    world.run(ws, workers=1, projects=["TCGA-BB"])  # まだ計画がない作業ディレクトリ
    assert json.loads((ws.plan / "caps.json").read_text())["projects"] == ["TCGA-BB"]
    world.run(ws, workers=1, projects=["TCGA-BB"])  # 同じ集合の再実行
    with pytest.raises(SystemExit):
        world.run(ws, workers=1)  # 全体にすると別の集合になる


def test_selected_files_of_slides_that_left_the_plan_are_removed(world):
    ws = world.workspace()
    world.run(ws, workers=1)
    sel_dir = ws.plan / "selected"
    ids = {p.stem for p in sel_dir.glob("*.parquet")}
    assert len(ids) == 12
    path = world.root / "meta" / "slides.parquet"
    df = pd.read_parquet(path)
    gone = "slide-3"
    df.loc[df["slide_id"] == gone, "included"] = False  # マニフェストで除外された
    df.to_parquet(path, index=False)

    world.run(ws, workers=1)
    assert {p.stem for p in sel_dir.glob("*.parquet")} == ids - {gone}
    assert gone not in set(pd.read_parquet(ws.plan / "summary.parquet")["slide_id"])

    # 別の集合を --force で計画しても，ほかのスライドのファイルは消さない
    world.run(ws, workers=1, projects=["TCGA-BB"], force=True)
    assert {p.stem for p in sel_dir.glob("*.parquet")} == ids - {gone}


def test_check_scope_ignores_an_unreadable_caps_file(world, tmp_path):
    ws = world.workspace()
    ws.plan.mkdir(parents=True)
    (ws.plan / "caps.json").write_text("{not json")
    slides = plan.load_slides(world.root / "meta" / "slides.parquet", None)
    assert plan.check_scope(ws, slides, limit=None, force=False) is True
