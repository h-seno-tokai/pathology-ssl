"""評価の回帰の基準（``tests/support/eval_golden.py``）: 学習中の軽い評価（固定したタイルの評価，症例のラベル，細胞核の種類，
SegPath）と，外のモデルの経路（timm の ViT の CLS・register・パッチの分け方，kaiko の入力の標準化のし直し），eva の backbone
を，合成の小さいデータと乱数の重みの小さいモデルで 1 回ずつ回し，出す値をビット単位で比べる．"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.support import eval_golden as EG

pytestmark = pytest.mark.eval_golden

TINY_M = {"preset": "M12", "width": 64, "depth": 3, "heads": 2, "moe_blocks": [1, 2],
          "moe": {"expert_hidden": 32, "shared_hidden": 32}}
TINY_D = {"preset": "D12", "width": 64, "depth": 2, "heads": 2}


class _Rec:
    """記録の代わり（スカラーと画像を辞書に集める）．"""

    enabled = True

    def __init__(self):
        self.scalars, self.images = {}, {}

    def write_scalars(self, step, d):
        self.scalars.update({k: float(v) for k, v in d.items()})

    def add_image(self, k, img, step):
        self.images[k] = torch.as_tensor(np.ascontiguousarray(img))


def _vit(spec, seed=0):
    from pathssl.backbone import build_vit

    torch.manual_seed(seed)
    return build_vit(spec).eval()


def _probe(n=24, size=64):
    """固定したタイルの評価の組（``build_probe_set`` の出力と同じキー）．"""
    from pathssl.train.probe import Probe

    g = torch.Generator().manual_seed(0)
    p = Probe.__new__(Probe)
    p.images = torch.randint(0, 256, (n, 3, size, size), generator=g, dtype=torch.uint8)
    p.device, p.batch, p.n = torch.device("cpu"), 7, n
    ar = torch.arange(n)
    p.attr = {"mag": ar % 4, "part": (ar // 4) % 2, "project": ar % 3, "organ": ar % 2, "institution": (ar // 2) % 3,
              "patient": ar // 2}
    p.map_idx = [0, 1, 2, 3]
    return p


def test_train_probe():
    p = _probe()
    out = {}
    for name, spec in (("moe", TINY_M), ("dense", TINY_D)):
        rec = _Rec()
        res = p.evaluate(_vit(spec), 5, rec)
        out[name] = {"result": EG.digest(res), "scalars": EG.digest(rec.scalars), "images": EG.digest(rec.images)}
    rec = _Rec()
    rspec = {"preset": "R18", "width": 64, "heads": 2, "depth": 3, "recurrent": {"prelude": 1, "core": 1, "coda": 1}}
    res = p.evaluate(_vit(rspec), 5, rec, rd_iters=[1, 2])  # Recurrent Depth の反復回数ごとの評価
    out["recurrent"] = {"result": EG.digest(res), "scalars": EG.digest(rec.scalars)}
    EG.check("train_probe", out)


def test_label_probes(tmp_path):
    from pathssl.train.label_probe import LabelProbe, NucleusProbe, SegPathProbe
    from tests.support.eval_worlds import fake_segpath_mini as _fake_segpath_mini, nuclei_data as _nuclei_data

    g = torch.Generator().manual_seed(0)
    n_case, per = 12, 4
    lab = torch.arange(n_case) % 3
    imgs = torch.randint(0, 255, (n_case * per, 3, 32, 32), generator=g, dtype=torch.uint8)
    torch.save({"images": imgs, "group": torch.arange(n_case).repeat_interleave(per),
                "group_names": [f"c{i}" for i in range(n_case)],
                "tasks": {"a": {"labels": lab.repeat_interleave(per), "classes": ["x", "y", "z"]}}}, tmp_path / "p.pt")
    torch.save(_nuclei_data(), tmp_path / "n.pt")
    _fake_segpath_mini(tmp_path / "s.pt")
    vit = _vit({**TINY_D, "patch": 8, "img_size": 32})
    out = {"label": LabelProbe(tmp_path / "p.pt", torch.device("cpu"), sizes=[32, 16], case_k=3,
                               mag="40x").evaluate(vit),  # 前の作り方（40x の 224）の集合
           "nuclei": NucleusProbe(tmp_path / "n.pt", [["k0"], ["k1"]], torch.device("cpu"), size=32, n_crops=8,
                                  dihedral=[0, 5], c=[0.1, 10.0]).evaluate(vit)}
    vit224 = _vit({**TINY_D, "patch": 16})
    out["segpath"] = SegPathProbe(tmp_path / "s.pt", torch.device("cpu"), c=[0.1, 10.0], batch=3,
                                  max_iter=30).evaluate(vit224)
    EG.check("label_probes", EG.digest(out))


def test_timm_and_kaiko_encoders():
    """外のモデルの経路（重みは乱数．timm の ViT の register の分け方と，kaiko の入力の標準化のし直し）．"""
    import timm

    from pathssl.bench.encoders import Encoder, Tag, TimmTokens, build_kaiko_vits16

    x = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(1))
    out = {}
    torch.manual_seed(0)
    m = timm.create_model("vit_tiny_patch16_224", pretrained=False, reg_tokens=4, num_classes=0, depth=2).eval()
    for kind in ("virchow2", "uni2h"):  # 同じ形（register つき）の乱数の重みで，種類ごとの経路を通す
        enc = Encoder("t", TimmTokens(m, 4), kind, [Tag("t")])
        out[kind] = EG.digest(enc(x, enc.tags[0], 0))
    torch.manual_seed(0)
    k = build_kaiko_vits16(pretrained=False).eval()
    enc = Encoder("k", k, "kaiko_vits16", [Tag("k")])
    out["kaiko_vits16"] = EG.digest(enc(x, enc.tags[0], 0))
    vit = _vit({"preset": "R18", "width": 64, "heads": 2, "depth": 3, "recurrent": {"prelude": 1, "core": 1, "coda": 1}})
    enc = Encoder("r", vit, "vit", [Tag("r_r2", 2, 0), Tag("r_r2_s1", 2, 1)])
    out["vit_recurrent"] = [EG.digest(enc(x, t, 3)) for t in enc.tags]
    EG.check("encoders", out)


def test_eva_backbone(tmp_path):
    from pathssl.bench.eva import build

    vit = _vit(TINY_D)
    ck = tmp_path / "teacher_000000001.pt"
    cfg = {"version": 2, "ssl": {"method": "dino"}, "model": dict(TINY_D)}
    torch.save({"config": cfg, "teacher": {f"backbone.{k}": v for k, v in vit.state_dict().items()}}, ck)
    x = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(2))
    out = {}
    for readout in ("cls", "mean"):
        b = build(ckpt=str(ck), readout=readout)
        with torch.no_grad():
            out[readout] = EG.digest(b(x))
    EG.check("eva_backbone", out)
