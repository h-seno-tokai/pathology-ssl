"""CLS を持つ backbone の 2 次元の RoPE（``model.rope_cls_coords``）と，CAPI 型にそろえた DINO の設定の試験．

1. 座標: トークン列 [CLS, register, パッチ] の座標．CLS は ``center`` なら画像ごとのパッチの座標の範囲の中心，``origin`` なら
   原点（角度 0．回さないのと同じ）．register とパッチの座標は CLS を持たない backbone と同じ．
2. CLS を持たない（CAPI 型の）backbone は項目を足す前と同じ（``rope_cls_coords`` は null，座標・表・出力がビット単位で同じ）．
3. 誤った組は止まる（CLS があるのに座標がない，CLS がないのに座標がある，learned で与える，知らない値）．
4. 隠し用のトークンに置き換えた位置も，その位置の座標で回る（同じトークンでも位置で出力が変わる）．CLS の forward は
   大きいクロップ（224）と小さいクロップ（98）の両方で通り，学習する位置埋め込みを持たない．
5. DINO の 2 本の設定は検査を通り，backbone と位置は比べる CAPI 型の設定と同じ（違うのは CLS と隠し用のトークンの項目だけ），
   隠し方は CAPI 型の塊にクロップを隠す確率 0.5 を足したもの，最適化・拡張は前の DINO の設定（土台）のまま．
6. GPU: DINO の ViT-S の設定で 2 回の更新が回り，損失が有限．
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

from pathssl.backbone import ViTSpec, build_vit, spec_from_dict
from pathssl.nn.pos import Rope2D, pixel_grid_coords, rope_tables, token_coords

REPO = Path(__file__).resolve().parents[2]
DINO_S = REPO / "configs/train/dino/di-d-s12-50m-p14-k1024-sq50.yaml"
DINO_B = REPO / "configs/train/dino/di-d-b12-100m-p14-k1024-sq50.yaml"
CA_BASE = REPO / "configs/train/base.yaml"
CA_S = REPO / "configs/train/sweep/ca-d-s12-50m-k1024-t0.03-r1.5-b4-m50.yaml"
CA_B = REPO / "configs/train/scale/ca-d-b12-330m.yaml"

ROPE = dict(pos="rope2d", rope_coords="pixel", rope_ref_size=224, rope_max_freq=6.0, rope_min_freq=6e-4,
            rope_register_coords="edge", rope_scale_reg_to_visible=True)
FORM = dict(norm_kind="rmsnorm", final_norm_affine=False, bias=False, use_layerscale=False, init="xavier")
DINO_SMALL = dict(width=32, depth=2, heads=2, registers=4, patch=14, img_size=224, cls_token=True, mask_token=True,
                  readout="cls", **FORM, **ROPE)
CAPI_SMALL = dict(DINO_SMALL, cls_token=False, mask_token=False, readout="mean")


# ---------------------------------------------------------------------------- 1. 座標


@pytest.mark.parametrize("n", [16, 7])  # 224 と 98 の入力（パッチ 14）
def test_cls_center_coords(n):
    vit = build_vit(ViTSpec(**DINO_SMALL, rope_cls_coords="center"))
    c = vit.rope_coords(n, n, None, "cpu")
    assert c.shape == (1, 1 + 4 + n * n, 2)
    patch = pixel_grid_coords(n, n, 14, 224)
    torch.testing.assert_close(c[0, 1 + 4:], patch, rtol=0, atol=0)
    mid = n / 2 * 14 / 224  # パッチの中心の座標の最小と最大の中点
    torch.testing.assert_close(c[0, 0], torch.tensor([mid, mid]), rtol=0, atol=1e-7)
    # register は CLS のない backbone と同じ（見せたパッチの範囲の 4 辺）
    torch.testing.assert_close(c[0, 1:1 + 4], token_coords(patch.unsqueeze(0), 4, "edge", True)[0, :4], rtol=0, atol=0)


def test_cls_center_follows_kept_patches():
    vit = build_vit(ViTSpec(**DINO_SMALL, rope_cls_coords="center"))
    keep = torch.tensor([[0, 1, 4, 5], [10, 11, 14, 15]])  # 4 × 4 の格子の左上と右下の 2 × 2
    c = vit.rope_coords(4, 4, keep, "cpu")
    p = pixel_grid_coords(4, 4, 14, 224)[keep]
    torch.testing.assert_close(c[:, 0], (p.amin(1) + p.amax(1)) / 2, rtol=0, atol=0)


def test_cls_origin_is_not_rotated():
    vit = build_vit(ViTSpec(**DINO_SMALL, rope_cls_coords="origin"))
    c = vit.rope_coords(16, 16, None, "cpu")
    assert torch.equal(c[0, 0], torch.zeros(2))
    cos, sin = rope_tables(c, vit.rope.freqs)
    assert torch.equal(cos[0, 0, 0], torch.ones_like(cos[0, 0, 0])) and torch.equal(sin[0, 0, 0], torch.zeros_like(sin[0, 0, 0]))


# ---------------------------------------------------------------------------- 2. CLS のない backbone は前と同じ


def test_capi_backbone_unchanged():
    spec = ViTSpec(**CAPI_SMALL)
    assert spec.rope_cls_coords is None
    vit = build_vit(spec)
    for keep in (None, torch.tensor([[0, 3, 5, 9], [1, 2, 7, 15]])):
        got = vit.rope_coords(4, 4, keep, "cpu")
        g = pixel_grid_coords(4, 4, 14, 224)
        patch = g.unsqueeze(0) if keep is None else g[keep]
        assert torch.equal(got, token_coords(patch, 4, "edge", True))
    # 部品の作り方も前と同じ（引数を省いた Rope2D と同じ設定）
    old = Rope2D(16, 6.0, 6e-4, "edge", True, coords="pixel", patch=14, ref_size=224)
    assert vit.rope.setting() == old.setting()
    assert vit.spec.n_prefix == 4


# ---------------------------------------------------------------------------- 3. 誤った組


@pytest.mark.parametrize("over,match", [
    (dict(rope_cls_coords=None), "rope_cls_coords"),
    (dict(rope_cls_coords="middle"), "rope_cls_coords"),
])
def test_bad_cls_coords_stop(over, match):
    with pytest.raises(ValueError, match=match):
        build_vit(ViTSpec(**{**DINO_SMALL, **over}))


def test_cls_coords_only_with_cls_and_rope():
    with pytest.raises(ValueError, match="rope_cls_coords"):
        build_vit(ViTSpec(**CAPI_SMALL, rope_cls_coords="center"))
    learned = {k: v for k, v in DINO_SMALL.items() if not k.startswith("rope_") and k != "pos"}
    with pytest.raises(ValueError, match="rope_cls_coords"):
        build_vit(ViTSpec(**learned, rope_cls_coords="center"))
    build_vit(ViTSpec(**learned))  # learned で CLS のあるものは今までどおり


# ---------------------------------------------------------------------------- 4. forward


@pytest.mark.parametrize("cls", ["center", "origin"])
def test_masked_positions_are_rotated(cls):
    torch.manual_seed(0)
    vit = build_vit(ViTSpec(**DINO_SMALL, rope_cls_coords=cls)).eval()
    assert vit.pos_embed is None and "pos_embed" not in vit.state_dict()
    x = torch.randn(1, 3, 224, 224)
    mask = torch.zeros(1, 256, dtype=torch.bool)
    mask[0, [0, 37, 255]] = True
    with torch.no_grad():
        out = vit(x, mask=mask)
    p = out["patch"][0]
    # 隠した 3 つは同じ隠し用のトークンから始まるが，位置で回るので出力が違う
    assert not torch.allclose(p[0], p[37]) and not torch.allclose(p[37], p[255])
    assert out["cls_token"].shape == (1, 32) and torch.equal(out["cls"], out["cls_token"])
    assert out["coords"].shape == (1, 1 + 4 + 256, 2)
    with torch.no_grad():
        small = vit(torch.randn(3, 3, 98, 98))
    assert small["patch"].shape == (3, 49, 32) and small["coords"].shape == (1, 1 + 4 + 49, 2)


def test_drop_path_training_forward():
    torch.manual_seed(0)
    vit = build_vit(ViTSpec(**{**DINO_SMALL, "drop_path": 0.5}, rope_cls_coords="center")).train()
    x = torch.randn(4, 3, 98, 98, requires_grad=True)
    vit(x)["cls"].sum().backward()
    assert torch.isfinite(x.grad).all()


# ---------------------------------------------------------------------------- 5. 設定


def _load(*files):
    from pathssl.train.config import load_train_config

    return load_train_config([str(f) for f in files])


# backbone の項目で CAPI 型と違ってよいもの（DINO の CLS の損失と iBOT の隠し用のトークン）
MODEL_DIFF = {"cls_token", "mask_token", "readout", "rope_cls_coords"}
DINO_BASE = REPO / "configs/train/dino/base.yaml"


@pytest.mark.parametrize("dino,capi,total", [(DINO_S, CA_S, 50_000_000), (DINO_B, CA_B, 100_000_000)], ids=["S", "B"])
def test_dino_config_matches_capi_where_intended(dino, capi, total):
    d, c, base = _load(dino), _load(CA_BASE, capi), _load(DINO_BASE)
    assert d["ssl"]["method"] == "dino" and c["ssl"]["method"] == "ca"
    sd, sc = spec_from_dict(d["model"]), spec_from_dict(c["model"])
    diff = {f.name for f in dataclasses.fields(ViTSpec) if getattr(sd, f.name) != getattr(sc, f.name)}
    assert diff == MODEL_DIFF, diff
    assert (sd.cls_token, sd.mask_token, sd.readout, sd.rope_cls_coords) == (True, True, "cls", "origin")
    # 隠し方: CAPI 型の塊の引数に，クロップを隠す確率 0.5（iBOT）を足したもの
    assert d["mask"]["kind"] == "ibot_squares" and c["mask"]["kind"] == "random_squares"
    assert d["mask"]["prob"] == 0.5
    assert {k: v for k, v in d["mask"].items() if k not in ("kind", "prob")} == \
        {k: v for k, v in c["mask"].items() if k != "kind"}
    assert d["ssl"]["out_dim"] == c["ca"]["n_clusters"] == 1024
    assert d["ssl"]["teacher_norm"] == "sinkhorn" and d["ssl"]["sinkhorn_iters"] == 3
    # DINO の方法として残した値: 最適化（サンプル数のほか）と ssl の残り，拡張（小さいクロップの大きさのほか）は土台のまま
    assert {k: v for k, v in d["optim"].items() if k != "total_samples"} == \
        {k: v for k, v in base["optim"].items() if k != "total_samples"}
    assert d["optim"]["total_samples"] == total
    keep = {"out_dim", "teacher_norm", "sinkhorn_iters"}
    assert {k: v for k, v in d["ssl"].items() if k not in keep} == {k: v for k, v in base["ssl"].items() if k not in keep}
    assert d["augment"] == {**base["augment"], "local_size": 98}
    assert d["data"] == base["data"]


# ---------------------------------------------------------------------------- 6. GPU で 2 回の更新


@pytest.mark.gpu
def test_dino_rope_trains_two_steps(tmp_path):
    from pathssl.train.config import load_train_config
    from tests.support.trainers import make_trainer, synthetic

    if not torch.cuda.is_available():
        pytest.skip("CUDA がない")
    cfg = load_train_config([str(DINO_S)], overrides=["optim.batch_size=4", "optim.total_samples=64",
                                                      "optim.compile=false"])
    tr = make_trainer(cfg, tmp_path, torch.device("cuda", 0))
    assert tr.student.backbone.rope is not None and tr.student.backbone.pos_embed is None
    before = [p.detach().clone() for p in tr.student.backbone.parameters()]
    for i in range(2):
        tr.train_step([synthetic(tr, 4, seed=i)])
    after = list(tr.student.backbone.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(after, before))
    assert all(torch.isfinite(p).all() for p in after)
