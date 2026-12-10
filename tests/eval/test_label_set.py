"""症例のラベルの軽い評価の集合（``pathssl.eval.label_set``）: 本番と同じ前処理（20x は 448 を LANCZOS で 224 に），倍率の選択，
課題ごとの層別の症例の選び方，評価（``LabelProbe``）が集合の倍率を確かめること．"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from pathssl.eval.label_set import build_label_set, file_mag, plan_label_set, read_label_tile, select_cases
from tests.data.support.tiff_builder import build_pyramid_svs


@pytest.fixture(scope="module")
def svs(tmp_path_factory):
    p = tmp_path_factory.mktemp("label_set") / "s.svs"
    p.write_bytes(build_pyramid_svs(1024, 1024, mpp=0.25, seed=0, factors=(1, 4))[0])
    return p


def test_20x_is_the_bench_tile_and_40x_is_not_resized(svs):
    import openslide

    from pathssl.bench.images import read_tile
    from pathssl.data.tiles.slide import to_rgb_on_white

    s = openslide.OpenSlide(str(svs))
    a = read_label_tile(s, 100, 200, "20x")
    assert a.size == (224, 224) and np.array_equal(np.asarray(a), np.asarray(read_tile(s, 100, 200)))
    b = read_label_tile(s, 100, 200, "40x")
    assert np.array_equal(np.asarray(b), np.asarray(to_rgb_on_white(s.read_region((100, 200), 0, (224, 224)))))
    assert not np.array_equal(np.asarray(a), np.asarray(b))
    with pytest.raises(ValueError):
        read_label_tile(s, 0, 0, "10x")


def test_build_and_probe_check_the_magnification(svs, tmp_path):
    from pathssl.eval.label_probe import LabelProbe

    cases = [{"case": "c0", "slide": svs, "xy": [(0, 0), (448, 0)]}, {"case": "c1", "slide": svs, "xy": [(0, 448)]}]
    d = build_label_set(cases, {"t": ({"c0": "A"}, ["A", "B"])}, mag="20x")
    assert d["images"].shape == (3, 3, 224, 224) and d["images"].dtype == torch.uint8
    assert d["group"].tolist() == [0, 0, 1] and d["group_names"] == ["c0", "c1"]
    assert d["tasks"]["t"]["labels"].tolist() == [0, 0, -1] and file_mag(d) == "20x"
    torch.save(d, tmp_path / "p.pt")
    assert LabelProbe(tmp_path / "p.pt", torch.device("cpu")).mag == "20x"  # 既定は 20x
    with pytest.raises(ValueError, match="倍率"):
        LabelProbe(tmp_path / "p.pt", torch.device("cpu"), mag="40x")
    assert file_mag({"images": None}) == "40x"  # meta の無い前の集合は 40x


def test_select_cases_is_stratified_and_deterministic():
    lab = pd.DataFrame({"case": [f"c{i}" for i in range(30)], "label": ["DLBCL"] * 20 + ["FL"] * 7 + ["Reactive"] * 3})
    got = select_cases(lab, per_class=5, seed=0)
    assert len(got) == 5 + 5 + 3 and got == select_cases(lab, per_class=5, seed=0)
    per = lab.set_index("case").loc[got].label.value_counts().to_dict()
    assert per == {"DLBCL": 5, "FL": 5, "Reactive": 3}  # 種類ごとに同じ数まで（少ない種類はすべて）
    assert select_cases(lab, per_class=5, seed=1) != got
    sub = select_cases(lab, per_class=5, seed=0, eligible=[f"c{i}" for i in range(10, 30)])
    assert set(sub) <= {f"c{i}" for i in range(10, 30)}


def test_config_default_and_set_magnification():
    from pathssl.train.schema import ProbeExtraConfig
    from tests.support.trainers import load_cfg

    assert ProbeExtraConfig().label_mag == "20x"
    assert load_cfg("ca-d-s12-227m.yaml")["probe_extra"]["label_mag"] == "40x"  # 設定で選べる


def test_each_task_is_stratified_by_its_own_labels():
    """3 クラスの課題の症例は 3 クラスのラベルの表から層別に選ぶ（11 クラスで選んだ症例に付いた 3 クラスのラベルを使わない）．"""
    l11 = pd.DataFrame({"case": [f"c{i}" for i in range(40)], "label": [f"k{i % 10}" for i in range(40)]})
    l3 = pd.DataFrame({"case": [f"c{i}" for i in range(40)],
                       "label": ["DLBCL"] * 30 + ["FL"] * 6 + ["Reactive"] * 4})
    cases, labels = plan_label_set({"t11": l11, "t3": l3}, per_class={"t11": 1, "t3": 4}, seed=0)
    per3 = pd.Series(labels["t3"]).value_counts().to_dict()
    assert per3 == {"DLBCL": 4, "FL": 4, "Reactive": 4}  # 3 クラスごとに同じ数
    assert len(labels["t11"]) == 10 and set(labels["t11"].values()) == {f"k{i}" for i in range(10)}
    assert set(cases) == set(labels["t11"]) | set(labels["t3"]) and len(cases) == len(set(cases))
    # 前のやり方（11 クラスで選んだ症例に 3 クラスのラベルを付ける）では 3 クラスが偏る
    old = l3.set_index("case").loc[list(labels["t11"])].label.value_counts().to_dict()
    assert old != per3



def test_training_eval_measures_only_the_three_class_subtype(svs, tmp_path, monkeypatch):
    """軽い評価で測る課題は課題の表の light.tasks（3 クラスの病型だけ）．集合にほかの課題があっても測らず，無ければ止める．"""
    from types import SimpleNamespace

    import pathssl.eval.callback as C
    import pathssl.eval.label_probe as LP
    from pathssl.eval.label_probe import LabelProbe
    from pathssl.eval.tasks import TASKS

    assert TASKS["case_label"].light["tasks"] == ["subtype3"]
    cases = [{"case": "c0", "slide": svs, "xy": [(0, 0)]}, {"case": "c1", "slide": svs, "xy": [(0, 448)]}]
    d = build_label_set(cases, {"subtype11": ({"c0": "A"}, ["A", "B"]), "subtype3": ({"c1": "B"}, ["A", "B"])})
    torch.save(d, tmp_path / "p.pt")
    assert set(LabelProbe(tmp_path / "p.pt", torch.device("cpu"), tasks=["subtype3"]).tasks) == {"subtype3"}
    assert set(LabelProbe(tmp_path / "p.pt", torch.device("cpu")).tasks) == {"subtype11", "subtype3"}
    with pytest.raises(ValueError, match="課題"):
        LabelProbe(tmp_path / "p.pt", torch.device("cpu"), tasks=["other"])
    got = {}

    class Spy:
        def __init__(self, *a, **kw):
            got.update(kw)

    monkeypatch.setattr(LP, "LabelProbe", Spy)
    cb = C.TrainingEval.__new__(C.TrainingEval)
    cb.engine = SimpleNamespace(cfg={"paths": {"probe_labels": str(tmp_path / "p.pt")}, "probe_extra": {}},
                                device=torch.device("cpu"))
    cb.extra_probes = []
    cb.init_extra_probes()
    assert got["tasks"] == ["subtype3"]
