"""合成のスライドで，症例の表からまとめまでを通す（コマンドの入口と設定の読み方も確かめる）．"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pathssl.bench import images as I
from pathssl.bench.__main__ import main
from tests.support.eval_worlds import N_CASES, TINY, bench_world  # noqa: F401

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return bench_world(tmp_path_factory.mktemp("bench"))


def _cli(root, *args):
    return main([args[0], "--config", str(root / "base.yaml"), "--config", str(root / "run.yaml"), *args[1:]])


@pytest.mark.slow
@pytest.mark.eval_golden
def test_end_to_end(world):
    root, ids = world
    work = root / "work"
    assert _cli(root, "prepare", "--workers", "1") == 0
    cases = pd.read_parquet(work / "cases.parquet")
    tiles = pd.read_parquet(work / "tiles20.parquet")
    c0 = cases.set_index("case_id").loc["case00"]
    assert c0.n_tile_cand < 4 and not c0.cls_selected
    assert cases.cls_selected.sum() == 10  # 5 症例ずつ
    assert (cases.set_index("case_id").loc[ids[3], "cnt_fold"] == 0) and (cases.cnt_fold > 0).sum() == 11
    assert len(tiles) == 10 * 4 and set(tiles.groupby("case_id").size()) == {4}

    assert _cli(root, "extract", "--device", "cpu") == 0
    assert not list((root / "stage").iterdir())  # 写したスライドは消える
    from pathssl.bench.extract import load_features

    sel = sorted(cases.case_id[cases.cls_selected])
    for tag in ("tiny", "tinyR_r1", "tinyR_r2"):
        got_ids, feat, meta = load_features(work / "features" / tag / "tiles20.pt")
        assert got_ids == sel and feat.shape == (10, 4, 64) and meta["batch"] == 3
    regions = pd.read_parquet(work / "regions40.parquet")
    assert len(regions) == 11 * 3
    imgs = I.read_region_tar(work / "regions40" / "case01.tar")
    assert len(imgs) == 3 and next(iter(imgs.values())).size == (288, 288)

    # 再開: 途中の結果から続けても，最初から通したものと同じ特徴になる
    first = load_features(work / "features" / "tinyR_r2" / "tiles20.pt")[1]
    shutil.rmtree(work / "features")
    assert _cli(root, "extract", "--device", "cpu") == 0
    assert torch.equal(load_features(work / "features" / "tinyR_r2" / "tiles20.pt")[1], first)

    # 数のラベル（ここでは作り物）を足して，トークン，学習，まとめ
    rng = np.random.default_rng(0)
    regions["n_a"] = rng.integers(0, 10, len(regions))
    regions["n_b"] = rng.integers(0, 5, len(regions))
    regions.to_parquet(work / "regions40.parquet")
    assert _cli(root, "tokens", "--device", "cpu", "--model", "tiny", "--model", "tinyR") == 0
    tok = torch.load(work / "tokens" / "tiny.pt", weights_only=False)
    assert tok["patch"].shape == (33, 196, 64) and tok["patch"].dtype == torch.float16
    assert _cli(root, "cls", "--device", "cpu", "--tag", "tiny", "--tag", "tinyR_r2") == 0
    assert _cli(root, "count", "--device", "cpu", "--tag", "tiny", "--tag", "tinyR_r2") == 0
    assert _cli(root, "summary") == 0
    s = pd.read_csv(work / "results" / "summary.csv")
    assert {"accuracy", "auroc", "normalized_mae", "accuracy_diff", "normalized_mae_diff"} <= set(s.metric)
    acc = s[(s.tag == "tiny") & (s.metric == "accuracy")].iloc[0]
    assert acc.lo <= acc.value <= acc.hi and acc.n == 10

    # ルーティング: MoE のモデルの記録と，領域の物体の輪郭（作り物）
    assert _cli(root, "tokens", "--device", "cpu", "--model", "tinyM") == 0
    rt = torch.load(work / "routes" / "tinyM.pt", weights_only=False)
    assert list(rt["routes"]) == [(1, 0)] and rt["routes"][(1, 0)].shape == (33, 196, 3)
    objs = [{"case_id": r.case_id, "index": r.index, "type": int(j % 3),
             "contour": [[r.x + 16 * j, r.y], [r.x + 16 * j + 15, r.y], [r.x + 16 * j + 15, r.y + 15], [r.x + 16 * j, r.y + 15]]}
            for r in regions.itertuples() for j in range(5)]
    pd.DataFrame(objs).to_parquet(root / "objects.parquet")
    assert main(["routing", "--config", str(root / "base.yaml"), "--config", str(root / "run.yaml"),
                 "--override", f"paths.objects={root / 'objects.parquet'}", "--tag", "tinyM", "--perm", "5"]) == 0
    tt = pd.read_csv(work / "results" / "routing" / "token_types.csv")
    assert len(tt) == 1 and tt.n_object_tokens.iloc[0] == 33 * 5
    ct = pd.read_csv(work / "results" / "routing" / "case_tests.csv")
    assert set(ct.test) == {"label_given_group", "group_given_label"}

    # 評価の回帰の基準: 作業の場所の出力（症例の表，特徴，トークン，振り分け，分類と数の学習の結果，まとめ）
    from tests.support import eval_golden as EG

    EG.check("bench_pipeline", EG.tree_digest(work, str(root), skip=("results.jsonl",)))
    # まとめの値は結果の形（pathssl.eval.results）でも書く（足しただけの形．基準の外）
    from pathssl.eval.results import read_results

    rows = read_results(work / "results" / "results.jsonl")
    assert len(rows) == len(s) and {r["mode"] for r in rows} == {"full"}
    assert [(r["model"], r["metric"]) for r in rows] == list(zip(s.tag, s.metric))
    for r, v in zip(rows, s.value):  # 表は csv の 17 桁，結果の形は float のまま
        assert (r["value"] is None) if v != v else r["value"] == pytest.approx(v, rel=1e-12)
