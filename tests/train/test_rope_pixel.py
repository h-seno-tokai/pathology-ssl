"""2 次元の RoPE のパッチの座標の取り方 ``model.rope_coords``（``unit`` と ``pixel``）の試験．

1. ``pixel`` の座標の式: 行 i，列 j のパッチは ((i + 0.5) · patch / ref_size，(j + 0.5) · patch / ref_size)．入力の大きさで
   割らない（パッチ 8・14・16，入力 112・224，長方形の格子）．register は見せたパッチの座標の範囲に写す．
2. 224・パッチ 14 では pixel の座標 = unit の座標 × 15/16 + 1/32（register も同じ 1 次の変換）なので，pixel（周波数 f）の
   encoder と predictor の注意の重みと出力は unit（周波数 f × 15/16）と一致する（学習の forward，途中の評価，load_teacher の経路）．
3. パッチ 8 で 112 の入力が 224 の入力の左上の一部のとき，重なる位置のパッチの座標と組の角度の差が同じ．
4. ``rope_coords`` の無い設定は unit と同じ（ビット単位）．
5. 誤った設定は止まる．
"""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch
import torch.nn.functional as F

from pathssl.backbone import CAPI_LAYOUT, ViTSpec, build_vit, spec_from_dict
from pathssl.eval.features import load_teacher
from pathssl.nn.norm import RMS_EPS
from pathssl.nn.pos import Rope2D, base_register_coords, grid_coords, pixel_grid_coords, rope_freqs, rope_tables
from pathssl.ssl import capi_predictor
from tests.support import golden as G
from tests.support.trainers import make_trainer

UNIT = dict(pos="rope2d", rope_max_freq=7.0, rope_min_freq=7e-4, rope_register_coords="edge",
            rope_scale_reg_to_visible=True)
PIXEL = dict(UNIT, rope_coords="pixel", rope_ref_size=224, rope_max_freq=6.0, rope_min_freq=6e-4)
SMALL = dict(width=32, depth=2, heads=2, registers=4, **CAPI_LAYOUT, readout="mean")
JEPA = {"pred_dim": 32, "pred_depth": 2, "pred_heads": 2, "n_clusters": 16, "pred_pos": "rope2d"}


def _want_pixel(h: int, w: int, p: int, ref: float) -> torch.Tensor:
    """式どおりの座標（float64 で計算して float32 に丸める）．"""
    out = [[(i + 0.5) * p / ref, (j + 0.5) * p / ref] for i in range(h) for j in range(w)]
    return torch.tensor(out, dtype=torch.float64).float()


def _pair(patch: int = 14, img: int = 224, depth: int = 2):
    """同じ重みの pixel（周波数 6 から 6e-4）と unit（周波数 × 15/16）の backbone と predictor．"""
    torch.manual_seed(0)
    sp = ViTSpec(**{**SMALL, "depth": depth}, patch=patch, img_size=img, **PIXEL)
    su = dataclasses.replace(sp, rope_coords="unit", rope_ref_size=None, rope_max_freq=6.0 * 15 / 16,
                             rope_min_freq=6e-4 * 15 / 16)
    vp, vu = build_vit(sp), build_vit(su)
    vu.load_state_dict(vp.state_dict())
    pp = capi_predictor(32, sp.grid, JEPA, capi=True, spec=sp, rope=vp.rope)
    pu = capi_predictor(32, su.grid, JEPA, capi=True, spec=su, rope=vu.rope)
    pu.load_state_dict(pp.state_dict())
    return (vp.eval(), pp.eval()), (vu.eval(), pu.eval())


# ---------------------------------------------------------------------------- 1. 座標の式


@pytest.mark.parametrize("patch", [8, 14, 16])
@pytest.mark.parametrize("img", [112, 224])
def test_pixel_coords_formula(patch, img):
    g = img // patch
    want = _want_pixel(g, g, patch, 224)
    torch.testing.assert_close(pixel_grid_coords(g, g, patch, 224), want, rtol=0, atol=1e-7)
    spec = ViTSpec(**SMALL, patch=patch, img_size=img, **PIXEL)
    vit = build_vit(spec)
    torch.testing.assert_close(vit.rope.patch_coords(g, g), want, rtol=0, atol=1e-7)
    c = vit.rope_coords(g, g, None, "cpu")
    torch.testing.assert_close(c[0, 4:], want, rtol=0, atol=1e-7)
    # 入力の大きさで割らない: 最初のパッチは patch / 448，最後のパッチは (g − 0.5) · patch / 224
    assert c[0, 4:].min().item() == pytest.approx(patch / 448)
    assert c[0, 4:].max().item() == pytest.approx((g - 0.5) * patch / 224)
    # register は見せたパッチ（ここでは全部）の座標の範囲に写した 4 辺
    lo, hi = patch / 448, (g - 0.5) * patch / 224
    torch.testing.assert_close(c[0, :4], lo + base_register_coords(4, "edge") * (hi - lo), rtol=0, atol=1e-6)


def test_pixel_coords_examples_and_rectangle():
    # 112 の入力でパッチ 8 なら 0.018 から 0.48，224 なら 0.018 から 0.98
    for img, top in ((112, 0.48), (224, 0.98)):
        g = pixel_grid_coords(img // 8, img // 8, 8, 224)
        assert g.min().item() == pytest.approx(4 / 224) and g.max().item() == pytest.approx(top, abs=5e-3)
    g = pixel_grid_coords(3, 5, 16, 224)  # 長方形の格子: 番号 = 行 × 5 + 列
    torch.testing.assert_close(g, _want_pixel(3, 5, 16, 224), rtol=0, atol=1e-7)
    assert g[7].tolist() == pytest.approx([1.5 * 16 / 224, 2.5 * 16 / 224])
    vit = build_vit(ViTSpec(**SMALL, patch=16, img_size=224, **PIXEL))
    x = torch.randn(1, 3, 48, 80)
    with torch.no_grad():
        out = vit(x)
    torch.testing.assert_close(out["coords"][0, 4:], _want_pixel(3, 5, 16, 224), rtol=0, atol=1e-7)


def test_pixel_registers_follow_visible_range():
    vit = build_vit(ViTSpec(**SMALL, patch=8, img_size=32, **PIXEL))
    keep = torch.tensor([[0, 1, 4, 5], [10, 11, 14, 15]])  # 4 × 4 の格子の左上と右下の 2 × 2
    c = vit.rope_coords(4, 4, keep, "cpu")
    g = _want_pixel(4, 4, 8, 224)
    torch.testing.assert_close(c[:, 4:], g[keep], rtol=0, atol=1e-7)
    for b in range(2):
        lo, hi = g[keep[b]].amin(0), g[keep[b]].amax(0)
        torch.testing.assert_close(c[b, :4], lo + base_register_coords(4, "edge") * (hi - lo), rtol=0, atol=1e-7)


# ---------------------------------------------------------------------------- 2. unit の周波数 × 15/16 との一致


def test_pixel_is_affine_in_unit_at_224_patch14():
    (vp, _), (vu, _) = _pair()
    keep = torch.stack([torch.randperm(256)[:90] for _ in range(3)])
    for k in (None, keep):
        cp, cu = vp.rope_coords(16, 16, k, "cpu"), vu.rope_coords(16, 16, k, "cpu")
        torch.testing.assert_close(cp, cu * 15 / 16 + 1 / 32, rtol=0, atol=1e-6)  # register も同じ 1 次の変換
    # パッチの座標は (i + 0.5) / 16 と i / 15
    torch.testing.assert_close(vp.rope_coords(16, 16, None, "cpu")[0, 4:20, 1], (torch.arange(16) + 0.5) / 16, rtol=0,
                               atol=1e-7)
    torch.testing.assert_close(vu.rope_coords(16, 16, None, "cpu")[0, 4:20, 1], torch.arange(16) / 15, rtol=0, atol=1e-7)


def _self_attn_weights(vit, x, keep):
    """最初のブロックの自己注意の重み (B, 頭, N, N)．"""
    t = vit.tokens(x, keep=keep)
    coords = vit.rope_coords(x.shape[-2] // vit.spec.patch, x.shape[-1] // vit.spec.patch, keep, "cpu")
    blk = vit.blocks[0]
    q, k, _ = blk.attn.parts(blk.norm1(t), vit.rope.tables(coords))
    return torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), -1)


def _cross_attn_weights(pred, mem, kw):
    """predictor の最初のブロックの cross-attention の重み (B, 頭, Q, 記憶)．"""
    blk = pred.blocks[0]
    q0 = pred.mask_token.expand(mem.shape[0], kw["q_coords"].shape[-2], -1)
    q, k, _ = blk.attn.parts(blk.norm_q(q0), blk.norm_kv(mem), pred.pos.rope.tables(kw["q_coords"]),
                             pred.pos.rope.tables(kw["k_coords"]))
    return torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), -1)


def test_pixel_matches_unit_with_scaled_frequency_in_training_forward():
    """学習の forward の経路（encoder に見せたパッチ，predictor の位置の引数は ``forward_kwargs``）で一致する．"""
    (vp, pp), (vu, pu) = _pair()
    torch.manual_seed(1)
    x = torch.randn(3, 3, 224, 224)
    perm = torch.stack([torch.randperm(256) for _ in range(3)])
    keep, query = perm[:, :90], perm[:, 90:98]
    with torch.no_grad():
        torch.testing.assert_close(_self_attn_weights(vp, x, keep), _self_attn_weights(vu, x, keep), rtol=1e-4, atol=1e-6)
        op, ou = vp(x, keep=keep), vu(x, keep=keep)
        torch.testing.assert_close(op["patch"], ou["patch"], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(op["prefix"], ou["prefix"], rtol=1e-4, atol=1e-5)
        kp = pp.pos.forward_kwargs(vp, x, keep, query, op, None)
        ku = pu.pos.forward_kwargs(vu, x, keep, query, ou, None)
        torch.testing.assert_close(kp["q_coords"], ku["q_coords"] * 15 / 16 + 1 / 32, rtol=0, atol=1e-6)
        torch.testing.assert_close(kp["q_coords"], _want_pixel(16, 16, 14, 224)[query], rtol=0, atol=1e-7)
        mem_p = torch.cat([op["prefix"], op["patch"]], 1)
        mem_u = torch.cat([ou["prefix"], ou["patch"]], 1)
        torch.testing.assert_close(_cross_attn_weights(pp, mem_p, kp), _cross_attn_weights(pu, mem_u, ku),
                                   rtol=1e-4, atol=1e-6)
        lp = pp(op["patch"], query, prefix=op["prefix"], **kp)
        lu = pu(ou["patch"], query, prefix=ou["prefix"], **ku)
        torch.testing.assert_close(lp, lu, rtol=1e-4, atol=1e-5)
        # 周波数をそろえない unit とは一致しない（照合が座標の違いを見分ける）
        vu2 = build_vit(dataclasses.replace(vu.spec, rope_max_freq=6.0, rope_min_freq=6e-4))
        vu2.load_state_dict(vp.state_dict())
        assert not torch.allclose(vu2.eval()(x, keep=keep)["patch"], op["patch"], atol=1e-3)


def test_pixel_matches_unit_with_scaled_frequency_in_pool():
    """評価の束ね方（readout pred．``pool_kwargs``）で一致する．"""
    (vp, pp), (vu, pu) = _pair()
    for v, p in ((vp, pp), (vu, pu)):
        v.spec, v.pooler = dataclasses.replace(v.spec, readout="pred"), p
    torch.manual_seed(2)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        a, b = vp(x), vu(x)
        torch.testing.assert_close(a["cls"], b["cls"], rtol=1e-4, atol=1e-5)
        # 束ね方の query は全パッチの pixel の座標
        kw = pp.pos.pool_kwargs(vp, x, a["coords"], "cpu")
        torch.testing.assert_close(kw["q_coords"][0], _want_pixel(16, 16, 14, 224), rtol=0, atol=1e-7)
        q = pp.blocks[0](pp.mask_token.expand(2, 256, -1), torch.cat([a["prefix"], a["patch"]], 1),
                         rope_tables(kw["q_coords"], vp.rope.freqs), rope_tables(a["coords"], vp.rope.freqs))
        torch.testing.assert_close(a["cls"], F.rms_norm(q, (32,), eps=RMS_EPS).mean(1), rtol=0, atol=0)


def test_pixel_checkpoint_reads_back_with_pixel_coords(tmp_path):
    """load_teacher（評価の経路）で読んだ pixel の teacher は pixel の座標で束ねる: 224 では unit の周波数 × 15/16 と一致し，
    学習と違う入力の大きさ（112）では入力の大きさで割らないので unit と違う（pixel の座標の式で作った束ね方と一致）．"""
    (vp, pp), (vu, pu) = _pair()
    model = dict(SMALL, patch=14, img_size=224, **PIXEL)
    teacher = {**{f"backbone.{k}": v for k, v in vp.state_dict().items()},
               **{f"predictor.{k}": v for k, v in pp.state_dict().items()}}
    path = tmp_path / "teacher.pt"
    torch.save({"config": {"version": 2, "model": model, "ssl": {"method": "ca"}, "ca": JEPA}, "teacher": teacher}, path)
    bb, _ = load_teacher(path, torch.device("cpu"))
    assert bb.rope.coords == "pixel" and bb.rope.ref_size == 224.0 and bb.pooler.pos.rope is bb.pos_enc
    vu.spec, vu.pooler = dataclasses.replace(vu.spec, readout="pred"), pu
    torch.manual_seed(3)
    for size in (224, 112):
        x = torch.randn(2, 3, size, size)
        n = size // 14
        with torch.no_grad():
            out = bb.eval()(x)
            torch.testing.assert_close(out["coords"][0, 4:], _want_pixel(n, n, 14, 224), rtol=0, atol=1e-7)
            mem = torch.cat([out["prefix"], out["patch"]], 1)
            q = pp.blocks[0](pp.mask_token.expand(2, n * n, -1), mem,
                             rope_tables(_want_pixel(n, n, 14, 224)[None], vp.rope.freqs),
                             rope_tables(out["coords"], vp.rope.freqs))
            torch.testing.assert_close(out["cls"], F.rms_norm(q, (32,), eps=RMS_EPS).mean(1), rtol=0, atol=1e-6)
            if size == 224:
                torch.testing.assert_close(out["cls"], vu(x)["cls"], rtol=1e-4, atol=1e-5)
            else:
                assert not torch.allclose(out["cls"], vu(x)["cls"], atol=1e-3)


def test_engine_paths_use_pixel_coords(tmp_path, monkeypatch):
    """共通の値（pixel）の学習の forward と途中の評価が，pixel の座標を predictor に渡す．"""
    cfg, _ = G.family_config("ca_base")
    assert (cfg["model"]["rope_coords"], cfg["model"]["rope_ref_size"]) == ("pixel", 224)
    with G.cpu_session():
        tr = make_trainer(cfg, tmp_path)
        net = tr.student
        assert net.backbone.rope.coords == "pixel" and net.predictor.pos.rope is net.backbone.pos_enc
        g, p = net.backbone.spec.grid, net.backbone.spec.patch
        x = torch.randn(2, 3, g * p, g * p)
        perm = torch.stack([torch.randperm(g * g) for _ in range(2)])
        keep, query = perm[:, :20], perm[:, 20:24]
        seen = {}
        orig = net.predictor.forward

        def spy(*a, **kw):
            seen.update(kw)
            return orig(*a, **kw)

        monkeypatch.setattr(net.predictor, "forward", spy)
        with torch.no_grad():
            net.train()(x, keep, query)
        torch.testing.assert_close(seen["q_coords"], _want_pixel(g, g, p, 224)[query], rtol=0, atol=1e-7)
        assert torch.equal(seen["k_coords"], net.backbone.rope_coords(g, g, keep, "cpu"))
        with tr._probe_backbone() as bb, torch.no_grad():
            for size in (g * p, 2 * g * p):
                xx = torch.randn(2, 3, size, size)
                out = bb.eval()(xx)
                n = size // p
                torch.testing.assert_close(out["coords"][0, bb.spec.registers:], _want_pixel(n, n, p, 224), rtol=0,
                                           atol=1e-7)
                kw = bb.pooler.pos.pool_kwargs(bb, xx, out["coords"], "cpu")
                torch.testing.assert_close(kw["q_coords"][0], _want_pixel(n, n, p, 224), rtol=0, atol=1e-7)


# ---------------------------------------------------------------------------- 3. 入力の大きさを変えても同じ距離は同じ角度


def test_same_pixel_offset_gives_same_angle_across_input_sizes():
    vit = build_vit(ViTSpec(**SMALL, patch=8, img_size=224, **PIXEL))
    small = vit.rope.patch_coords(14, 14)  # 112 の入力（224 の入力の左上の一部）
    big = vit.rope.patch_coords(28, 28)
    rows, cols = torch.meshgrid(torch.arange(14), torch.arange(14), indexing="ij")
    same = (rows * 28 + cols).reshape(-1)  # 112 の格子の (i, j) は 224 の格子の (i, j)
    torch.testing.assert_close(small, big[same], rtol=0, atol=0)
    f = vit.rope.freqs
    a_small = small[:, None, :, None] * f - small[None, :, :, None] * f
    a_big = big[same][:, None, :, None] * f - big[same][None, :, :, None] * f
    torch.testing.assert_close(a_small, a_big, rtol=0, atol=0)
    # 隣のパッチの最大の周波数の角度は 2π × 6 × 8 / 224（π の手前）
    assert (big[1, 1] - big[0, 1]).item() * f[0].item() == pytest.approx(2 * math.pi * 6 * 8 / 224, rel=1e-5)
    # unit では同じ画素のずれ（隣のパッチ）の座標の差が 112 で 1/13，224 で 1/27 と違う
    u = Rope2D(16, 6.0, 6e-4, "edge", True)
    step = [(u.patch_coords(g, g)[1, 1] - u.patch_coords(g, g)[0, 1]).item() for g in (14, 28)]
    assert step == pytest.approx([1 / 13, 1 / 27])


@pytest.mark.parametrize("patch, want", [(8, 1.35), (14, 2.36), (16, 2.69)])
def test_base_max_frequency_neighbour_angle_is_below_pi(patch, want):
    f = rope_freqs(64, 6.0, 6e-4)
    g = pixel_grid_coords(2, 2, patch, 224)
    assert ((g[2, 0] - g[0, 0]) * f[0]).item() == pytest.approx(want, abs=5e-3) and want < math.pi


# ---------------------------------------------------------------------------- 4. キーの無い設定は unit


def test_missing_rope_coords_is_unit_bit_for_bit():
    torch.manual_seed(0)
    base = ViTSpec(**SMALL, patch=8, img_size=32, **UNIT)
    a = build_vit(base).eval()
    b = build_vit(dataclasses.replace(base, rope_coords="unit")).eval()
    b.load_state_dict(a.state_dict())
    assert a.rope.coords == "unit" and a.rope.setting() == b.rope.setting()
    x = torch.randn(2, 3, 32, 48)
    keep = torch.stack([torch.randperm(24)[:9] for _ in range(2)])
    with torch.no_grad():
        for k in (None, keep):
            oa, ob = a(x, keep=k), b(x, keep=k)
            assert torch.equal(oa["coords"], ob["coords"]) and torch.equal(oa["patch"], ob["patch"])
    assert torch.equal(a.rope_coords(4, 6, None, "cpu")[0, 4:], grid_coords(4, 6))
    # キーが無い設定は unit として読む
    spec = spec_from_dict({"preset": "D12", **CAPI_LAYOUT, "readout": "mean", "registers": 16, **UNIT})
    assert spec.rope_coords is None and build_vit(spec).rope.coords == "unit"


def test_base_config_uses_pixel_coords():
    from pathssl.train.config import load_train_config

    m = load_train_config([G.CURRENT_BASE])["model"]
    assert (m["pos"], m["rope_coords"], m["rope_ref_size"], m["rope_max_freq"], m["rope_min_freq"]) == (
        "rope2d", "pixel", 224, 6.0, 6e-4)
    assert (m["patch"], m["img_size"], m["rope_register_coords"], m["rope_scale_reg_to_visible"]) == (14, 224, "edge", True)
    vit = build_vit(spec_from_dict(m))
    assert vit.rope.coords == "pixel" and vit.rope.ref_size == 224.0 and vit.rope.patch == 14
    torch.testing.assert_close(vit.rope.freqs[[0, -1]], torch.tensor([6.0, 6e-4]) * 2 * math.pi)


# ---------------------------------------------------------------------------- 5. 誤った設定


@pytest.mark.parametrize("bad", [
    dict(rope_ref_size=None), dict(rope_ref_size=0), dict(rope_ref_size=-224), dict(rope_ref_size=True),
    dict(rope_ref_size="224"), dict(rope_coords="unit"), dict(rope_coords="patch"), dict(rope_coords="Pixel"),
    dict(rope_coords="patch", rope_ref_size=None),
])
def test_bad_rope_coords_stop(bad):
    """構成の検査（``check_pos``）が設定のキーの名前を挙げて止める．"""
    with pytest.raises(ValueError, match="model.rope_"):
        build_vit(ViTSpec(**SMALL, patch=8, img_size=32, **{**PIXEL, **bad}))


@pytest.mark.parametrize("bad", [dict(rope_coords="pixel"), dict(rope_coords="unit"), dict(rope_ref_size=224)])
def test_learned_rejects_rope_coord_keys(bad):
    with pytest.raises(ValueError, match="learned"):
        build_vit(ViTSpec(width=32, depth=2, heads=2, img_size=32, patch=8, **bad))


@pytest.mark.parametrize("over", ["model.rope_ref_size=null", "model.rope_coords=unit", "model.rope_coords=grid",
                                  "model.rope_ref_size=0"])
def test_bad_rope_coords_in_config_stop(over):
    from pathssl.methods.jepa_parts import check_capi_config
    from pathssl.train.config import load_train_config

    cfg = load_train_config([G.CURRENT_BASE], overrides=["paths.runs=/runs", over])
    with pytest.raises((SystemExit, ValueError)):
        check_capi_config(cfg, spec_from_dict(cfg["model"]))


def test_predictor_rope_must_match_backbone():
    sp = ViTSpec(**SMALL, patch=8, img_size=32, **PIXEL)
    su = dataclasses.replace(sp, rope_coords="unit", rope_ref_size=None)
    vp, vu = build_vit(sp), build_vit(su)
    with pytest.raises(ValueError, match="座標の取り方"):
        capi_predictor(32, sp.grid, JEPA, capi=True, spec=sp, rope=vu.rope)
    pu = capi_predictor(32, su.grid, JEPA, capi=True, spec=su, rope=vu.rope)
    vp.spec, vp.pooler = dataclasses.replace(sp, readout="pred"), pu
    with pytest.raises(ValueError, match="座標の取り方"):
        vp(torch.randn(1, 3, 32, 32))
    with pytest.raises(ValueError):
        Rope2D(16, 6.0, 6e-4, "edge", True, coords="pixel", patch=8)
    with pytest.raises(ValueError):
        Rope2D(16, 6.0, 6e-4, "edge", True, coords="unit", ref_size=224)
