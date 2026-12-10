import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pathssl.train.label_probe import LabelProbe, NucleusProbe, SegPathProbe, case_knn_balanced_accuracy
from tests.support.eval_worlds import fake_segpath_mini as _fake_segpath_mini, nuclei_data as _nuclei_data
from tests.support.trainers import build_trainer, load_cfg


class Pool(torch.nn.Module):
    """パッチ 8 の平均の色を 8 次元にしたトークンと，その平均を cls にする backbone の代わり．"""
    def forward(self, x):
        t = F.avg_pool2d(x, 8).flatten(2).transpose(1, 2)  # (B, n, 3)
        t = torch.cat([t, t ** 2, t[..., :2] * 0.0], -1)
        return {"cls": t.mean(1), "patch": t}


def test_case_knn_separable():
    z = torch.cat([torch.randn(10, 4) * 0.01 + torch.tensor([5.0, 0, 0, 0]),
                   torch.randn(10, 4) * 0.01 + torch.tensor([0, 5.0, 0, 0])])
    y = torch.tensor([0] * 10 + [1] * 10)
    assert case_knn_balanced_accuracy(z, y, k=3) == 1.0


def test_label_probe(tmp_path):
    g = torch.Generator().manual_seed(0)
    n_case, per = 12, 4
    lab = torch.arange(n_case) % 3
    imgs = torch.randint(0, 40, (n_case * per, 3, 32, 32), generator=g, dtype=torch.uint8)
    for i in range(n_case * per):  # 症例のラベルの色を強く
        imgs[i, int(lab[i // per])] += 200
    group = torch.arange(n_case).repeat_interleave(per)
    y3 = lab.repeat_interleave(per)
    y2 = torch.where(y3 == 2, -1, y3)
    torch.save({"images": imgs, "group": group, "group_names": [f"c{i}" for i in range(n_case)],
                "tasks": {"a": {"labels": y3, "classes": ["x", "y", "z"]}, "b": {"labels": y2, "classes": ["x", "y"]}}},
               tmp_path / "p.pt")
    p = LabelProbe(tmp_path / "p.pt", torch.device("cpu"), sizes=[32, 16], case_k=3, mag="40x")
    out = p.evaluate(Pool())
    for pre in ("probe_label", "probe_label_mean"):
        for t in ("a", "b"):
            for lv in ("tile", "case"):
                for s in (32, 16):
                    assert out[f"{pre}/{t}_{lv}/r{s}"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        LabelProbe(tmp_path / "p.pt", torch.device("cpu"), sizes=[64], mag="40x")
    q = LabelProbe(tmp_path / "p.pt", torch.device("cpu"), sizes=[32], case_k=3, per_group=2, mag="40x")
    assert len(q.images) == n_case * 2 and torch.equal(torch.bincount(q.group), torch.full((n_case,), 2))
    assert torch.equal(q.images[:2], imgs[:2]) and torch.equal(q.images[2:4], imgs[4:6])
    assert q.evaluate(Pool())["probe_label/a_case/r32"] == pytest.approx(1.0)


def test_nucleus_probe(tmp_path):
    d = _nuclei_data()
    torch.save(d, tmp_path / "n.pt")
    p = NucleusProbe(tmp_path / "n.pt", [["k0"], ["k1"]], torch.device("cpu"), size=32, n_crops=8, dihedral=[0, 5],
                     c=10.0)
    e = p.eplan
    nw = e["nucleus_window"]
    nuc = d["nuclei"]
    for j in range(len(nw)):  # 選んだ窓に核の箱が収まる
        assert e["image"][nw[j]] == nuc["image"][j]
        assert e["x0"][nw[j]] <= nuc["left"][j] and nuc["right"][j] <= e["x0"][nw[j]] + 31
        assert e["y0"][nw[j]] <= nuc["top"][j] and nuc["bottom"][j] <= e["y0"][nw[j]] + 31
    assert set(np.unique(p.plan["t"])) <= {0, 5}
    out = p.evaluate(Pool())
    assert out["probe_nuclei/macro_f1"] > 0.8
    with pytest.raises(ValueError):
        NucleusProbe(tmp_path / "n.pt", [["zz"]], torch.device("cpu"), size=32)


def test_extra_probe_segpath(tmp_path):
    """paths.probe_segpath が null なら途中の評価に加わらず，パスを与えると probe_extra/segpath_smooth/ を記録する．"""
    repo = Path(__file__).resolve().parents[2]
    cfg = load_cfg("ca-d-s12-227m.yaml", overrides=[
        "optim.batch_size=8", "optim.compile=false", "ca.n_clusters=64", "ca.compile_clustering=false"])
    cfg["paths"]["probe_nuclei"] = None
    tr = build_trainer(cfg, Path(tempfile.mkdtemp(dir=tmp_path)), torch.device("cpu"))
    tr.evaluator.init_extra_probes()
    assert tr.evaluator.extra_probes == []
    _fake_segpath_mini(tmp_path / "mini.pt")
    tr.cfg["paths"]["probe_segpath"] = str(tmp_path / "mini.pt")
    tr.evaluator.init_extra_probes()
    assert len(tr.evaluator.extra_probes) == 1 and isinstance(tr.evaluator.extra_probes[0], SegPathProbe)
    got = {}
    tr.rec.write_scalars = lambda step, d: got.update(d)
    tr.evaluator.evaluate_extra_probes(1)
    assert set(got) >= {"probe_extra/segpath_smooth/dice", "probe_extra/segpath_smooth/val_dice",
                        "probe_extra/segpath_smooth/log10_c", "probe_extra/seconds"}
    assert 0.0 <= got["probe_extra/segpath_smooth/dice"] <= 1.0


def test_mmap_probes_give_the_same_values(tmp_path):
    """probe_extra.mmap（ファイルの写像のまま持つ）でも，症例のラベルと SegPath の値は写さないときと同じ．"""
    P = Pool
    _fake_segpath_mini(tmp_path / "s.pt")
    a = SegPathProbe(tmp_path / "s.pt", torch.device("cpu")).evaluate(P())
    b = SegPathProbe(tmp_path / "s.pt", torch.device("cpu"), mmap=True).evaluate(P())
    assert a == b
    g = torch.Generator().manual_seed(0)
    imgs = torch.randint(0, 255, (24, 3, 32, 32), generator=g, dtype=torch.uint8)
    torch.save({"images": imgs, "group": torch.arange(6).repeat_interleave(4), "group_names": list("abcdef"),
                "tasks": {"t": {"labels": (torch.arange(6) % 2).repeat_interleave(4), "classes": ["x", "y"]}}},
               tmp_path / "l.pt")
    kw = dict(sizes=[32], case_k=3, mag="40x")
    assert (LabelProbe(tmp_path / "l.pt", torch.device("cpu"), **kw).evaluate(P())
            == LabelProbe(tmp_path / "l.pt", torch.device("cpu"), mmap=True, **kw).evaluate(P()))


def test_extra_probe_segpath_list_names_and_mean(tmp_path):
    """paths.probe_segpath を課題ごとのファイルの列にすると，課題の名前（SEGPATH_NAMES）で記録し，Dice の平均も記録する．"""
    repo = Path(__file__).resolve().parents[2]
    cfg = load_cfg("ca-d-s12-227m.yaml", overrides=[
        "optim.batch_size=8", "optim.compile=false", "ca.n_clusters=64", "ca.compile_clustering=false"])
    cfg["paths"]["probe_nuclei"] = None
    files = []
    for task in ("panCK_Epithelium", "CD235a_RBC"):
        _fake_segpath_mini(tmp_path / f"{task}.pt")
        d = torch.load(tmp_path / f"{task}.pt", weights_only=False)
        d["task"] = task
        torch.save(d, tmp_path / f"{task}.pt")
        files.append(str(tmp_path / f"{task}.pt"))
    tr = build_trainer(cfg, Path(tempfile.mkdtemp(dir=tmp_path)), torch.device("cpu"))
    tr.cfg["paths"]["probe_segpath"] = files
    tr.cfg["probe_extra"]["mmap"] = True
    tr.evaluator.init_extra_probes()
    assert [p.name for p in tr.evaluator.extra_probes] == ["segpath_epithelium", "segpath_rbc"]
    got = {}
    tr.rec.write_scalars = lambda step, d: got.update(d)
    tr.evaluator.evaluate_extra_probes(1)
    dice = [got["probe_extra/segpath_epithelium/dice"], got["probe_extra/segpath_rbc/dice"]]
    assert got["probe_extra/segpath_mean/dice"] == pytest.approx(sum(dice) / 2)
    d = torch.load(tmp_path / "CD235a_RBC.pt", weights_only=False)
    d["task"] = "unknown"
    torch.save(d, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="記録の名前"):
        SegPathProbe(tmp_path / "bad.pt", torch.device("cpu"), name=None)


def test_probes_take_external_timm_models(tmp_path):
    """固定したタイルの評価と症例のラベルの評価は，外のモデル（timm の ViT を包んだ TimmTokens．MoE の記録を持たない）でも回る．"""
    import timm

    from pathssl.eval.encoders import TimmTokens, module_kind
    from pathssl.eval.probe import Probe
    from pathssl.train.records import Recorder

    torch.manual_seed(0)
    m = TimmTokens(timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, reg_tokens=2,
                                     img_size=32, patch_size=8), 2, kind="virchow2").eval()
    assert module_kind(m) == "virchow2" and module_kind(Pool()) == "vit"
    n = 32
    g = torch.Generator().manual_seed(1)
    attr = {k: torch.randint(0, 2, (n,), generator=g) for k in ("project", "organ", "institution")}
    torch.save({"images": torch.randint(0, 255, (n, 3, 32, 32), generator=g, dtype=torch.uint8),
                "mag": torch.arange(n) % 4, "part": (torch.arange(n) >= 24).long(), "patient": torch.arange(n),
                "map_idx": torch.tensor([0, 1]), **attr}, tmp_path / "probe.pt")
    out = Probe(tmp_path / "probe.pt", torch.device("cpu"), batch=8).evaluate(m, 0, Recorder(tmp_path, 1, 1, enabled=False))
    assert "probe/knn_project/40x" in out and not any(k.startswith("probe_route/") for k in out)
