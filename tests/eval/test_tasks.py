"""評価の課題の登録の表（``pathssl.eval.tasks``），結果の形（``pathssl.eval.results``），評価のエンコーダの口
（``pathssl.eval.encoders.encode``），学習中の評価の口（``pathssl.eval.callback``）．"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

from pathssl.eval.results import Result, light_rows, read_results, summary_rows, write_results
from pathssl.eval.tasks import BENCH_TASKS, TASKS, task_of_scalar

REPO = Path(__file__).resolve().parents[2]


def test_light_values_are_the_training_defaults():
    """軽い評価の値は，学習の設定の既定値（probe_extra）と評価の部品の既定値と同じ．"""
    import inspect

    from pathssl.eval.label_probe import LabelProbe, NucleusProbe, SegPathProbe
    from pathssl.train.schema import ProbeExtraConfig

    d = ProbeExtraConfig()
    lab, nuc, seg = TASKS["case_label"].light, TASKS["nuclei_types"].light, TASKS["segpath"].light
    assert (lab["sizes"], lab["case_k"]) == (d.label_sizes, d.case_k)
    assert (nuc["size"], nuc["n_crops"], nuc["dihedral"], nuc["n_pixels"], nuc["c"]) == (
        d.nuclei_size, d.nuclei_n_crops, d.nuclei_dihedral, d.nuclei_n_pixels, d.nuclei_c)
    assert (seg["name"], seg["c"], seg["batch"], seg["max_iter"]) == (d.segpath_name, d.segpath_c, d.segpath_batch,
                                                                      d.segpath_max_iter)
    sig = inspect.signature(NucleusProbe).parameters
    assert (sig["size"].default, sig["n_crops"].default, list(sig["dihedral"].default), sig["max_iter"].default,
            sig["inner"].default) == (nuc["size"], nuc["n_crops"], nuc["dihedral"], nuc["max_iter"], nuc["inner"])
    assert nuc["inner"] == 2  # C を選ぶ内側の交差検証の組の数（軽い評価）
    assert list(inspect.signature(LabelProbe).parameters["sizes"].default) == lab["sizes"]
    assert inspect.signature(SegPathProbe).parameters["max_iter"].default == seg["max_iter"]


def test_full_values_are_the_patch_config():
    """本番の評価の値は ``configs/patch/base.yaml`` と同じ．軽い評価と違うのは件数と反復の数（と C の候補の数）だけ．"""
    p = yaml.safe_load((REPO / "configs" / "patch" / "base.yaml").read_text(encoding="utf-8"))
    nuc, seg = TASKS["nuclei_types"], TASKS["segpath"]
    pr = p["probe"]
    for t in (nuc, seg):
        assert (t.full["c_min"], t.full["c_max"], t.full["n_c"], t.full["max_iter"]) == (
            pr["c_min"], pr["c_max"], pr["n_c"], pr["max_iter"])
    n = p["nuclei"]
    assert (nuc.full["size"], nuc.full["n_crops"], nuc.full["n_pixels"], nuc.full["inner"]) == (
        n["crop"], n["n_crops"], n["n_pixels"], n["inner"])
    assert n["inner"] == 4
    assert nuc.light["size"] == nuc.full["size"] and nuc.light["n_pixels"] == nuc.full["n_pixels"]
    assert set(nuc.light["dihedral"]) <= set(nuc.full["dihedral"])


def test_val_equals_test_is_documented_for_crc():
    for name, split in (("crc", "val"),):
        assert "検証と試験に同じ組" in TASKS[name].note
        text = (REPO / "configs" / "bench" / "eva" / f"{name}.yaml").read_text(encoding="utf-8")
        assert "検証と試験に同じ組" in text
        cfg = yaml.safe_load(text.split("---", 1)[1])
        dm = cfg["data"]["init_args"]["datasets"]
        splits = {k: v["init_args"]["split"] for k, v in dm.items() if k in ("val", "test")}
        assert splits.get("val") == split  # 検証の組は公表の試験の組


def test_slide_level_readout_is_cls():
    """下流の評価の症例の分類のタイルの特徴は CLS（Virchow2 も CLS だけ．パッチの平均を足さない）．"""
    from pathssl.bench.extract import TileFeatureWriter
    from pathssl.eval.encoders import Encoder, Tag

    class Fake(torch.nn.Module):
        def forward(self, x):
            b = x.shape[0]
            return {"cls": torch.full((b, 4), 1.0), "reg": torch.zeros(b, 4, 4), "patch": torch.full((b, 16, 4), 2.0)}

    enc = Encoder("v", Fake(), "virchow2", [Tag("v")])
    w = TileFeatureWriter([enc], batch=2, device=torch.device("cpu"))
    from PIL import Image

    w.add([Image.new("RGB", (224, 224))] * 2)
    assert torch.equal(w.feats["v"][0].float(), torch.ones(2, 4))
    assert TASKS["case_label"].readout[0] == "cls" and "patch" in TASKS["nuclei_types"].readout


def test_task_of_scalar():
    assert task_of_scalar("probe/knn_project/20x") == "tcga_knn"
    assert task_of_scalar("probe_route/mag/b01") == "tcga_knn"
    assert task_of_scalar("probe_label/a_case/r224") == "case_label"
    assert task_of_scalar("probe_nuclei/macro_f1") == "nuclei_types"
    assert task_of_scalar("probe_extra/segpath_smooth/dice") == "segpath"
    assert task_of_scalar("other/x") == "other" and BENCH_TASKS["cls"] == "case_label"


def test_results_roundtrip(tmp_path):
    rows = light_rows({"probe/rankme/20x": 3.5, "probe_extra/seconds": 1.0, "probe_nuclei/macro_f1": float("nan")},
                      model="M", checkpoint="step 5", seed=0, commit="abc", samples=40)
    path = tmp_path / "r.jsonl"
    write_results(path, rows)
    write_results(path, rows)  # 足す
    got = read_results(path)
    assert len(got) == 4 and got[0] == {"model": "M", "checkpoint": "step 5", "task": "tcga_knn", "mode": "light",
                                        "metric": "probe/rankme/20x", "value": 3.5, "ci_low": None, "ci_high": None,
                                        "seed": 0, "commit": "abc", "extra": {"samples": 40}}
    assert got[1]["value"] is None  # NaN は null
    s = pd.DataFrame({"tag": ["t"], "task": ["cls"], "metric": ["accuracy"], "value": [0.5], "lo": [0.2], "hi": [0.8],
                      "n": [10]})
    write_results(path, summary_rows(s, commit="c"), append=False)
    got = read_results(path)
    assert got == [{"model": "t", "checkpoint": "", "task": "case_label", "mode": "full", "metric": "accuracy",
                    "value": 0.5, "ci_low": 0.2, "ci_high": 0.8, "seed": None, "commit": "c", "extra": {"n": 10}}]
    with pytest.raises(ValueError):
        Result("m", "", "t", "medium", "x", 1.0)


def test_encode_is_the_one_path(monkeypatch):
    """評価の口 encode: 本研究の backbone（自動混合精度は pathssl.amp，iters と layers を渡す，Recurrent Depth の乱数を設定して
    外す，有限の確かめ）．"""
    from pathssl.eval.encoders import Encoder, Tag, encode
    from pathssl.backbone import build_vit

    torch.manual_seed(0)
    vit = build_vit({"preset": "R18", "width": 64, "heads": 2, "depth": 3,
                     "recurrent": {"prelude": 1, "core": 1, "coda": 1}}).eval()
    x = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        a = encode(vit, x, iters=2, generator=torch.Generator().manual_seed(4))
        assert vit.state_generator is None  # 外す
        vit.set_state_generator(torch.Generator().manual_seed(4))
        b = vit(x, iters=2)
        vit.set_state_generator(None)
    assert torch.equal(a["cls"], b["cls"]) and torch.equal(a["patch"], b["patch"])
    enc = Encoder("r", vit, "vit", [Tag("r", 2, 3)])
    assert torch.equal(enc(x, enc.tags[0], 1)["cls"], a["cls"])  # 種は batch_index + offset = 4
    bad = build_vit({"preset": "D12", "width": 64, "heads": 2, "depth": 2}).eval()
    with torch.no_grad():
        bad.patch_embed.weight.fill_(float("nan"))
        encode(bad, x)  # 確かめなければ通る
        import pathssl.amp as A

        monkeypatch.setattr(A, "amp_dtype", lambda device: torch.float16)  # 溢れを確かめるのは float16 のとき
        encode(bad, x)
        with pytest.raises(FloatingPointError, match="z の"):
            encode(bad, x, check="z")


def test_training_eval_writes_light_results(tmp_path):
    """学習中の評価は記録と同じ値を結果の形（mode light）で <出力>/results.jsonl に足す．"""
    from pathssl.eval.callback import TrainingEval
    from tests.support import golden as G
    from tests.support.trainers import make_trainer
    from tests.support.eval_worlds import fake_segpath_mini as _fake_segpath_mini

    cfg, _ = G.family_config("ca_d")
    tr = make_trainer(cfg, tmp_path, run_dir=tmp_path / "run")
    assert isinstance(tr.evaluator, TrainingEval) and tr.evaluator.probe is None
    _fake_segpath_mini(tmp_path / "mini.pt")
    tr.cfg["paths"]["probe_segpath"] = str(tmp_path / "mini.pt")
    tr.evaluator.init_extra_probes()
    got = {}
    tr.rec.write_scalars = lambda step, d: got.update(d)
    tr.evaluator.evaluate_extra_probes(3)
    rows = read_results(tmp_path / "run" / "results.jsonl")
    assert {r["metric"]: r["value"] for r in rows} == {k: v for k, v in got.items() if not k.endswith("/seconds")}
    assert {r["task"] for r in rows} == {"segpath"} and {r["mode"] for r in rows} == {"light"}
    assert rows[0]["checkpoint"] == "step 3" and rows[0]["extra"] == {"samples": 3 * tr.batch}


def test_patch_summaries_in_the_result_format(tmp_path):
    from pathssl.patch.__main__ import _write_results

    t = pd.DataFrame({"model": ["A"], "accuracy_mean": [0.8], "accuracy_sd": [0.1], "macro_f1_mean": [0.7],
                      "macro_f1_sd": [0.05]})
    _write_results(tmp_path / "n.jsonl", "nuclei_types", t)
    got = read_results(tmp_path / "n.jsonl")
    assert [(r["metric"], r["value"], r["extra"]) for r in got] == [("accuracy", 0.8, {"sd": 0.1}),
                                                                    ("macro_f1", 0.7, {"sd": 0.05})]
    s = pd.DataFrame({"model": ["A", "A"], "task": ["x", "mean"], "dice_pooled": [0.5, 0.5], "lo": [0.4, 0.3],
                      "hi": [0.6, 0.7], "C": [1.0, None]})
    _write_results(tmp_path / "s.jsonl", "segpath", s)
    got = read_results(tmp_path / "s.jsonl")
    assert [(r["task"], r["extra"]["task"], r["ci_low"], r["ci_high"]) for r in got] == [
        ("segpath", "x", 0.4, 0.6), ("segpath", "mean", 0.3, 0.7)]


def test_training_eval_after_step_intervals(tmp_path):
    """エンジンは after_step だけを呼ぶ: 固定したタイルの評価は probe_every ごと（Recurrent Depth の反復回数ごとの評価は
    probe_iters_every ごと），ほかの評価は probe_extra_every ごと．"""
    from tests.support import golden as G
    from tests.support.trainers import make_trainer

    cfg, _ = G.family_config("di_r18")
    tr = make_trainer(cfg, tmp_path, run_dir=tmp_path / "run")
    tr.probe_every, tr.probe_iters_every, tr.probe_extra_every = 2, 6, 3
    calls = []

    class FakeProbe:
        def evaluate(self, bb, step, rec, rd_iters):
            calls.append(("probe", step, rd_iters))
            return {"probe/x": 1.0}

    tr.evaluator.probe = FakeProbe()
    tr.evaluator.extra_probes = ["x"]
    tr.evaluator.evaluate_extra_probes = lambda step: calls.append(("extra", step, None))
    for step in range(1, 13):
        tr.evaluator.after_step(step)
    it = list(range(1, 7))
    assert calls == [("probe", 2, None), ("extra", 3, None), ("probe", 4, None), ("probe", 6, it), ("extra", 6, None),
                     ("probe", 8, None), ("extra", 9, None), ("probe", 10, None), ("probe", 12, it),
                     ("extra", 12, None)]


def test_training_eval_passes_the_light_inner(monkeypatch, tmp_path):
    """学習中の評価は細胞核の評価に課題の表の軽い評価の inner を渡す．"""
    from types import SimpleNamespace

    import pathssl.eval.callback as C
    import pathssl.eval.label_probe as LP

    got = {}

    class Spy:
        def __init__(self, *a, **kw):
            got.update(kw)

    monkeypatch.setattr(LP, "NucleusProbe", Spy)
    cb = C.TrainingEval.__new__(C.TrainingEval)
    cb.engine = SimpleNamespace(cfg={"paths": {"probe_nuclei": str(tmp_path / "n.pt")}, "probe_extra": {}},
                                device=torch.device("cpu"))
    cb.extra_probes = []
    cb.init_extra_probes()
    assert got["inner"] == TASKS["nuclei_types"].light["inner"]
