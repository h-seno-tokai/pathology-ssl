"""CAPI の公開コードの 2 次元の RoPE（``model.pos: rope2d`` と ``ca.pred_pos: rope2d``）の試験．

1. 座標・register の座標・周波数が公開コードの仕様の値（格子の各軸を [0, 1]，4 辺，見せたパッチの範囲に写す，7 から 7e-4）．
2. 回し方: 長さを保つ，パッチどうしの注意の重みが座標の差だけで決まる，行 = 列のトークンでは公開コードの角度の並べ方と一致．
3. backbone: 位置埋め込みを持たない，どの大きさでも動く，keep の並べ替えに同変，位置を使う，構成の検査．
4. drop_path は画像ごとの表の行を選ぶ（自己注意と cross-attention），勾配の再計算で同じ勾配，MoE の負荷の記録．
5. predictor: query と key の座標の受け渡し（学習の forward では生徒の格子），pool，保存→load_teacher→readout pred．
6. 設定: model.pos と ca.pred_pos の組，rope_* の欠け，pred_pos_grad・pred_pos_mem，別の実装の rope・rope_base のキーは止める．
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from pathssl.backbone import CAPI_LAYOUT, DEFAULT_LAYOUT
from pathssl.eval.features import load_teacher
from pathssl.backbone import ViTSpec, build_vit, spec_from_dict
from pathssl.nn.pos.rope2d import (apply_rope, base_register_coords, grid_coords, rope_freqs, rope_tables,
                                     rotate_half, token_coords)
from pathssl.nn.block import Block
from pathssl.nn.mlp import MLP
from pathssl.nn.norm import RMS_EPS
from pathssl.ssl import capi_predictor, pred_pos_of
from pathssl.ssl.predictor import CrossBlock

REPO = Path(__file__).resolve().parents[2]
ROPE = dict(pos="rope2d", rope_max_freq=7.0, rope_min_freq=7e-4, rope_register_coords="edge",
            rope_scale_reg_to_visible=True)
SMALL = dict(width=32, depth=2, heads=2, img_size=32, patch=8, registers=4, **CAPI_LAYOUT, readout="mean", **ROPE)
JEPA = {"pred_dim": 32, "pred_depth": 2, "pred_heads": 2, "n_clusters": 16, "pred_pos": "rope2d"}


def _load(*files: str, overrides=()):
    from tests.support.trainers import load_cfg

    return load_cfg(*files, overrides=overrides)


def _pred(spec: ViTSpec, drop_path: float = 0.0):
    return capi_predictor(spec.width, spec.grid, JEPA, capi=True, drop_path=drop_path, spec=spec)


# ---------------------------------------------------------------------------- 1. 座標と周波数


def test_coordinates_registers_and_frequencies():
    g = grid_coords(2, 3)  # 番号 = 行 × 3 + 列，各軸を [0, 1]
    assert g.tolist() == [[0, 0], [0, 0.5], [0, 1], [1, 0], [1, 0.5], [1, 1]]
    assert grid_coords(1, 1).tolist() == [[0, 0]]
    assert base_register_coords(4, "edge").tolist() == [[0, 0], [1, 0], [1, 1], [0, 1]]
    e = base_register_coords(16, "edge")
    c = [0, 0.25, 0.5, 0.75]
    want = [[v, 0] for v in c] + [[1, v] for v in c] + [[1 - v, 1] for v in c] + [[0, 1 - v] for v in c]
    assert torch.equal(e, torch.tensor(want))
    assert torch.equal(base_register_coords(8, "zeros"), torch.zeros(8, 2))
    with pytest.raises(ValueError):
        base_register_coords(6, "edge")
    # 見せたパッチの各軸の最小・最大に写す（画像ごと）
    patch = torch.tensor([[[0.2, 0.5], [0.6, 0.1]], [[0.0, 0.0], [1.0, 1.0]]])
    tc = token_coords(patch, 4, "edge", True)
    assert torch.allclose(tc[0, :4], torch.tensor([[0.2, 0.1], [0.6, 0.1], [0.6, 0.5], [0.2, 0.5]]))
    assert torch.equal(tc[1, :4], base_register_coords(4, "edge")) and torch.equal(tc[:, 4:], patch)
    assert torch.equal(token_coords(patch, 4, "edge", False)[0, :4], base_register_coords(4, "edge"))
    f = rope_freqs(16, 7.0, 7e-4)
    assert f.shape == (4,) and torch.allclose(f[[0, -1]], torch.tensor([7.0, 7e-4]) * 2 * torch.pi)
    assert torch.allclose(f[1:] / f[:-1], torch.full((3,), (1e-4) ** (1 / 3)))
    with pytest.raises(ValueError):
        rope_freqs(18, 7.0, 7e-4)


# ---------------------------------------------------------------------------- 2. 回し方


def _official_angle_rope(x, coords, f):
    """公開コードの角度の並べ方（[行 f, 行 f, 列 f, 列 f]．rotate_half は同じ）．"""
    ang = torch.cat([coords[..., :1] * f, coords[..., :1] * f, coords[..., 1:] * f, coords[..., 1:] * f], -1)[:, None]
    return x * ang.cos() + rotate_half(x) * ang.sin()


def test_rotation_keeps_norm_relative_and_matches_official_on_diagonal():
    torch.manual_seed(0)
    f = rope_freqs(32, 7.0, 7e-4)
    coords = torch.rand(2, 12, 2)
    q, k = torch.randn(2, 3, 12, 32), torch.randn(2, 3, 12, 32)
    rq = apply_rope(q, rope_tables(coords, f))
    torch.testing.assert_close(rq.norm(dim=-1), q.norm(dim=-1))

    def scores(c):
        t = rope_tables(c, f)
        return apply_rope(q, t) @ apply_rope(k, t).transpose(-1, -2)

    base = scores(coords)
    for shift in ([0.3, -0.7], [-1.0, 0.0], [0.0, 2.5]):
        torch.testing.assert_close(scores(coords + torch.tensor(shift)), base, rtol=1e-4, atol=1e-4)
    assert not torch.allclose(scores(coords.flip(-1)), base, atol=1e-2)  # 行と列を入れ替えると変わる
    diag = torch.rand(2, 12, 1).expand(-1, -1, 2)
    assert torch.equal(apply_rope(q, rope_tables(diag, f)), _official_angle_rope(q, diag, f))
    assert not torch.allclose(rq, _official_angle_rope(q, coords, f), atol=1e-2)  # 行 ≠ 列では並べ方が違う


# ---------------------------------------------------------------------------- 3. backbone


def test_backbone_has_no_position_embedding_and_any_size():
    torch.manual_seed(0)
    vit = build_vit(ViTSpec(**SMALL)).eval()
    assert vit.pos_embed is None
    assert not any("pos_embed" in k or "rope" in k for k in vit.state_dict())
    assert not any("rope" in n or "pos_embed" in n for n, _ in vit.named_parameters())
    with torch.no_grad():
        for h, w in ((32, 32), (64, 64), (48, 40)):
            out = vit(torch.randn(2, 3, h, w))
            n = (h // 8) * (w // 8)
            assert out["patch"].shape == (2, n, 32) and out["coords"].shape == (1, 4 + n, 2)
    with pytest.raises(ValueError, match="位置埋め込み"):
        vit.patch_pos_embed(torch.zeros(1, 3, 32, 32))


def test_rotation_of_bf16_is_float32_then_cast_back():
    """bf16 の入力も，座標・角度・回転を float32 で計算してから bf16 に戻す（bf16 で計算したものとは違う）．"""
    torch.manual_seed(0)
    f = rope_freqs(64, 7.0, 7e-4)
    coords = torch.rand(2, 40, 2)
    x = (torch.randn(2, 4, 40, 64) * 3).bfloat16()
    t = rope_tables(coords, f)
    assert t[0].dtype == t[1].dtype == torch.float32
    got = apply_rope(x, t)
    assert got.dtype == torch.bfloat16
    xf = x.float()
    assert torch.equal(got, (xf * t[0] + rotate_half(xf) * t[1]).to(torch.bfloat16))
    cb, sb = t[0].bfloat16(), t[1].bfloat16()  # bf16 で計算すると（公開コードの bf16 の学習）丸めが違う
    assert not torch.equal(got, x * cb + rotate_half(x) * sb)


def _reference_encoder(vit, x, keep):
    """capi_rope の encoder の独立の参照（pathssl.nn.pos.rope2d を使わずに書く）: トークン列 [register, 残したパッチ] の
    全トークンの q と k を，register は見せたパッチの範囲に写した 4 辺の座標，パッチは格子の [0, 1] の座標で回す．
    角度の列は [行 f, 列 f, 行 f, 列 f]，組は (j, j + D/2)．ブロックは capi の pre-norm（RMSNorm，LayerScale なし）．"""
    s = vit.spec
    b = x.shape[0]
    h, w = x.shape[-2] // s.patch, x.shape[-1] // s.patch
    e = vit.patch_embed(x).flatten(2).transpose(1, 2)
    e = torch.stack([e[i, keep[i]] for i in range(b)])
    toks = torch.cat([vit.register_tokens.expand(b, -1, -1), e], 1)
    rows = torch.arange(h).repeat_interleave(w) / (h - 1)
    cols = torch.arange(w).repeat(h) / (w - 1)
    pc = torch.stack([torch.stack([rows[k], cols[k]], -1) for k in keep])  # (B, K, 2)
    n4 = s.registers // 4
    c = torch.arange(n4) / n4
    edge = torch.cat([torch.stack([c, torch.zeros(n4)], -1), torch.stack([torch.ones(n4), c], -1),
                      torch.stack([1 - c, torch.ones(n4)], -1), torch.stack([torch.zeros(n4), 1 - c], -1)])
    lo, hi = pc.min(1, keepdim=True).values, pc.max(1, keepdim=True).values
    coords = torch.cat([lo + edge * (hi - lo), pc], 1)  # (B, R + K, 2)
    hd = s.width // s.heads
    q4 = hd // 4
    freq = 7.0 * (7.0 / 7e-4) ** (-torch.arange(q4, dtype=torch.float64) / (q4 - 1)) * 2 * torch.pi
    freq = freq.float()
    ang = torch.cat([coords[..., :1] * freq, coords[..., 1:] * freq] * 2, -1)[:, None]  # (B, 1, N, hd)

    def rot(t):
        a, bb = t[..., : hd // 2], t[..., hd // 2:]
        return t * ang.cos() + torch.cat([-bb, a], -1) * ang.sin()

    z = toks
    for blk in vit.blocks:
        hh = blk.norm1(z)
        n = z.shape[1]
        qkv = blk.attn.qkv(hh).view(b, n, 3, s.heads, hd).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rot(qkv[0]), rot(qkv[1]), qkv[2])
        z = z + blk.attn.proj(y.transpose(1, 2).reshape(b, n, s.width))
        z = z + blk.ffn(blk.norm2(z))
    return F.rms_norm(z, (s.width,), eps=RMS_EPS), coords


def test_encoder_rotates_q_and_k_of_all_tokens():
    """encoder の自己注意は，register（写した 4 辺の座標）とパッチの全トークンの q と k を回す（独立の参照と比べる）．"""
    torch.manual_seed(0)
    spec = ViTSpec(**{**SMALL, "registers": 8, "img_size": 48, "depth": 2})
    vit = build_vit(spec).eval()
    x = torch.randn(3, 3, 48, 40)
    keep = torch.stack([torch.randperm(30)[:11] for _ in range(3)])
    with torch.no_grad():
        out = vit(x, keep=keep)
        ref, coords = _reference_encoder(vit, x, keep)
        torch.testing.assert_close(out["coords"], coords, rtol=0, atol=1e-6)
        got = torch.cat([out["prefix"], out["patch"]], 1)
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)
        # register の座標を変えると出力が変わる（register も回している）
        moved = coords.clone()
        moved[:, :8] = moved[:, :8].flip(1)
        orig = vit.rope_coords
        vit.rope_coords = lambda *a, **k: moved
        try:
            alt = vit(x, keep=keep)
        finally:
            vit.rope_coords = orig
        assert not torch.allclose(torch.cat([alt["prefix"], alt["patch"]], 1), got, atol=1e-3)


def test_backbone_is_equivariant_to_patch_order_and_uses_position():
    torch.manual_seed(0)
    vit = build_vit(ViTSpec(**SMALL)).eval()
    x = torch.randn(2, 3, 32, 32)
    perm = torch.stack([torch.randperm(16) for _ in range(2)])
    with torch.no_grad():
        full = vit(x)
        part = vit(x, keep=perm)
        torch.testing.assert_close(part["patch"], full["patch"].gather(1, perm[..., None].expand(-1, -1, 32)),
                                   rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(part["prefix"], full["prefix"], rtol=1e-4, atol=1e-5)  # register の座標も同じ範囲
        a = vit(x)["patch"]
        b = vit(torch.roll(x, shifts=8, dims=-1))["patch"]
    assert not torch.allclose(torch.roll(a.view(2, 4, 4, 32), 1, dims=2).view(2, 16, 32), b, atol=1e-3)


def test_keep_scales_registers_per_image():
    torch.manual_seed(0)
    vit = build_vit(ViTSpec(**SMALL))
    keep = torch.tensor([[0, 1, 4, 5], [10, 11, 14, 15]])  # 左上と右下の 2 × 2
    c = vit.rope_coords(4, 4, keep, "cpu")
    t = 1 / 3
    assert torch.allclose(c[0, :4], torch.tensor([[0, 0], [t, 0], [t, t], [0, t]]))
    assert torch.allclose(c[1, :4], torch.tensor([[2 * t, 2 * t], [1, 2 * t], [1, 1], [2 * t, 1]]))
    assert torch.equal(c[:, 4:], grid_coords(4, 4)[keep])


@pytest.mark.parametrize("bad", [
    dict(rope_max_freq=None), dict(rope_min_freq=None), dict(rope_register_coords=None),
    dict(rope_scale_reg_to_visible=None), dict(rope_register_coords="corner"), dict(rope_scale_reg_to_visible=1),
    dict(registers=6), dict(width=36), dict(DEFAULT_LAYOUT, readout="cls"), dict(pos="rope"),
    dict(rope_min_freq=8.0),
])
def test_backbone_spec_checks(bad):
    with pytest.raises((ValueError, NotImplementedError)):
        build_vit(ViTSpec(**{**SMALL, **bad}))


def test_learned_rejects_rope_keys_and_other_rope_keys():
    for k, v in ROPE.items():
        if k == "pos":
            continue
        with pytest.raises(ValueError, match="learned"):
            build_vit(ViTSpec(width=32, depth=2, heads=2, img_size=32, patch=8, **{k: v}))
    with pytest.raises(ValueError, match="不明"):
        spec_from_dict({"preset": "D12", "pos": "rope", "rope_base": 100.0})
    with pytest.raises(ValueError, match="model.pos"):
        build_vit(spec_from_dict({"preset": "D12", "pos": "rope", "readout": "mean"}))
    from pathssl.backbone import RecurrentSpec
    with pytest.raises((ValueError, NotImplementedError)):
        build_vit(ViTSpec(**{**SMALL, "recurrent": RecurrentSpec()}))


# ---------------------------------------------------------------------------- 4. drop_path，勾配の再計算，MoE


def _manual_drop(x, fn, drop, seed):
    """drop_residual の手計算（rows を自分で引いて，その行の表で fn を呼ぶ）．"""
    torch.manual_seed(seed)
    b = x.shape[0]
    n = max(int(b * (1 - drop)), 1)
    rows = torch.randperm(b)[:n]
    return torch.index_add(x, 0, rows, fn(x.index_select(0, rows), rows), alpha=b / n)


def test_block_drop_path_selects_table_rows():
    torch.manual_seed(0)
    blk = Block(32, 2, lambda: MLP(32, 128, bias=False), 0.1, "pre", norm_kind="rmsnorm", bias=False, use_layerscale=False,
                drop_path=0.5).train()
    x = torch.randn(4, 9, 32)
    t = rope_tables(torch.rand(4, 9, 2), rope_freqs(16, 7.0, 7e-4))  # 画像ごとに違う表
    torch.manual_seed(3)
    got = blk(x, t)

    def manual_with_rows(pick):
        torch.manual_seed(3)
        b = x.shape[0]
        n = max(int(b * 0.5), 1)
        r1 = torch.randperm(b)[:n]
        h = torch.index_add(x, 0, r1, blk.ls1(blk.attn(blk.norm1(x.index_select(0, r1)), pick(r1))), alpha=b / n)
        r2 = torch.randperm(b)[:n]
        return torch.index_add(h, 0, r2, blk.ls2(blk.ffn(blk.norm2(h.index_select(0, r2)))), alpha=b / n)

    want = manual_with_rows(lambda r: (t[0][r], t[1][r]))
    assert torch.equal(got, want)
    wrong = manual_with_rows(lambda r: (t[0][: len(r)], t[1][: len(r)]))  # 行を選ばない表では違う
    assert not torch.allclose(got, wrong, atol=1e-4)


def test_cross_block_drop_path_selects_table_rows():
    torch.manual_seed(0)
    blk = CrossBlock(32, 32, 2, 128, capi=True, drop_path=0.5).train()
    q, mem = torch.randn(4, 3, 32), torch.randn(4, 7, 32)
    f = rope_freqs(16, 7.0, 7e-4)
    tq, tk = rope_tables(torch.rand(4, 3, 2), f), rope_tables(torch.rand(4, 7, 2), f)
    torch.manual_seed(3)
    got = blk(q, mem, tq, tk)
    torch.manual_seed(3)
    b, n = 4, 2
    r1 = torch.randperm(b)[:n]
    h = torch.index_add(q, 0, r1, blk.attn(blk.norm_q(q[r1]), mem[r1], (tq[0][r1], tq[1][r1]), (tk[0][r1], tk[1][r1])),
                        alpha=b / n)
    r2 = torch.randperm(b)[:n]
    want = torch.index_add(h, 0, r2, blk.mlp(blk.norm2(h[r2])), alpha=b / n)
    assert torch.equal(got, want)


@pytest.mark.parametrize("moe", [(), (0, 1)])
def test_checkpointing_gives_same_grads_and_moe_records(moe):
    spec = ViTSpec(**{**SMALL, "moe_blocks": moe, "drop_path": 0.5})
    x = torch.randn(4, 3, 32, 32)
    keep = torch.stack([torch.randperm(16)[:9] for _ in range(4)])
    grads = []
    for ck in (0, True):
        torch.manual_seed(0)
        vit = build_vit(spec).train()
        vit.set_checkpointing(ck)
        vit.set_route_recording(True)
        torch.manual_seed(1)
        out = vit(x, keep=keep)
        (out["patch"].square().sum() + out["prefix"].sum()).backward()
        grads.append({n: p.grad.clone() for n, p in vit.named_parameters() if p.grad is not None})
        for _, m in vit.moe_layers():  # 4 枚のうち 2 枚だけを FFN に通す（register 4 個と残したパッチ 9 個）
            fwd = [r for r in m.records if r.grad]
            assert fwd and all(r.tokens == 2 * (4 + 9) and r.rows.numel() == 2 for r in fwd)
    assert grads[0].keys() == grads[1].keys()
    for n in grads[0]:
        torch.testing.assert_close(grads[1][n], grads[0][n], rtol=0, atol=0)


# ---------------------------------------------------------------------------- 5. predictor


def test_predictor_requires_coords_and_is_equivariant():
    torch.manual_seed(0)
    spec = ViTSpec(**SMALL)
    p = _pred(spec).eval()
    assert p.rope and not hasattr(p, "pos_embed") and not any("rope" in k for k in p.state_dict())
    mem, prefix = torch.randn(2, 10, 32), torch.randn(2, 4, 32)
    kc, qc = torch.rand(2, 14, 2), torch.rand(2, 5, 2)
    tgt = torch.randint(0, 16, (2, 5))
    with torch.no_grad():
        out = p(mem, tgt, prefix=prefix, q_coords=qc, k_coords=kc)
        assert out.shape == (2, 5, 16)
        qp = torch.tensor([4, 0, 3, 1, 2])
        torch.testing.assert_close(p(mem, tgt[:, qp], prefix=prefix, q_coords=qc[:, qp], k_coords=kc), out[:, qp],
                                   rtol=1e-4, atol=1e-5)
        mp = torch.randperm(10)
        kc2 = torch.cat([kc[:, :4], kc[:, 4:][:, mp]], 1)
        torch.testing.assert_close(p(mem[:, mp], tgt, prefix=prefix, q_coords=qc, k_coords=kc2), out, rtol=1e-4, atol=1e-5)
        assert not torch.allclose(p(mem, tgt, prefix=prefix, q_coords=qc.flip(-1), k_coords=kc), out, atol=1e-4)
        # query と key を回すので，両方を同じだけずらしても変わらず，key だけずらすと変わる
        sh = torch.tensor([0.3, -0.2])
        torch.testing.assert_close(p(mem, tgt, prefix=prefix, q_coords=qc + sh, k_coords=kc + sh), out, rtol=1e-4,
                                   atol=1e-4)
        assert not torch.allclose(p(mem, tgt, prefix=prefix, q_coords=qc, k_coords=kc + sh), out, atol=1e-4)
    for kw in (dict(q_coords=qc), dict(k_coords=kc), dict(q_coords=qc, k_coords=kc, mem_idx=tgt),
               dict(q_coords=qc, k_coords=kc[:, :5]), dict(q_coords=qc, k_coords=kc, pos=torch.zeros(16, 32))):
        with pytest.raises(ValueError):
            p(mem, tgt, prefix=prefix, **kw)
    sincos = capi_predictor(32, 4, {**JEPA, "pred_pos": "sincos"}, capi=True,
                            spec=ViTSpec(width=32, depth=2, heads=2, img_size=32, patch=8))
    with pytest.raises(ValueError, match="rope2d"):
        sincos(mem, tgt, prefix=prefix, q_coords=qc, k_coords=kc)


def test_pool_is_first_block_on_all_positions_and_readout():
    torch.manual_seed(0)
    spec = ViTSpec(**SMALL)
    vit, p = build_vit(spec).eval(), _pred(spec).eval()
    vit.spec, vit.pooler = dataclasses.replace(spec, readout="pred"), p
    f = rope_freqs(16, 7.0, 7e-4)
    with torch.no_grad():
        for h, w in ((32, 32), (64, 48)):
            x = torch.randn(3, 3, h, w)
            out = vit(x)
            g = grid_coords(h // 8, w // 8)
            q = p.blocks[0](p.mask_token.expand(3, len(g), -1), torch.cat([out["prefix"], out["patch"]], 1),
                            rope_tables(g[None], f), rope_tables(out["coords"], f))
            torch.testing.assert_close(out["cls"], F.rms_norm(q, (32,), eps=RMS_EPS).mean(1), rtol=0, atol=0)
            assert torch.equal(out["coords"][0, :4], base_register_coords(4, "edge"))  # 隠さない画像の register は 4 辺
    learned = build_vit(ViTSpec(width=32, depth=2, heads=2, img_size=32, patch=8, registers=4, **CAPI_LAYOUT, readout="pred"))
    learned.pooler = p
    with pytest.raises(ValueError, match="組"):
        learned(torch.randn(1, 3, 32, 32))


def test_training_forward_passes_student_grid_coords(monkeypatch):
    """学習の forward は，query の座標を生徒の格子の番号から，key の座標を生徒の encoder が回した座標から作る．"""
    from pathssl.train.jepa import JEPANet

    torch.manual_seed(0)
    spec = ViTSpec(**{**SMALL, "img_size": 64, "drop_path": 0.1})
    net = JEPANet(build_vit(spec), "capi", JEPA)
    assert net.predictor.rope and net.pred_pos_grad is None
    assert net.predictor.pos.rope is net.backbone.pos_enc  # predictor は backbone の RoPE の部品をそのまま使う
    g = spec.grid
    x = torch.randn(2, 3, spec.img_size, spec.img_size)
    perm = torch.stack([torch.randperm(g * g) for _ in range(2)])
    keep, query = perm[:, : g * g // 3], perm[:, g * g // 3: g * g // 3 + 5]
    seen = {}
    orig = net.predictor.forward

    def spy(*a, **kw):
        seen.update(kw)
        return orig(*a, **kw)

    monkeypatch.setattr(net.predictor, "forward", spy)
    net.train()
    out = net(x, keep, query)
    assert torch.equal(seen["q_coords"], grid_coords(g, g)[query])
    assert torch.equal(seen["k_coords"], net.backbone.rope_coords(g, g, keep, "cpu"))
    assert "mem_idx" not in seen and "pos" not in seen
    loss = out["pred"].float().sum()
    loss.backward()
    assert net.backbone.patch_embed.weight.grad is not None and net.predictor.mask_token.grad is not None


@pytest.mark.parametrize("size", [32, 48])
def test_checkpoint_roundtrip(tmp_path, size):
    torch.manual_seed(0)
    spec = ViTSpec(**SMALL)
    vit, pred = build_vit(spec), _pred(spec)
    teacher = {**{f"backbone.{k}": v for k, v in vit.state_dict().items()},
               **{f"predictor.{k}": v for k, v in pred.state_dict().items()}}
    cfg = {"version": 2, "model": dict(SMALL), "ssl": {"method": "ca"}, "ca": JEPA}
    path = tmp_path / "teacher.pt"
    torch.save({"config": cfg, "teacher": teacher}, path)
    bb, _ = load_teacher(path, torch.device("cpu"))
    assert bb.spec.readout == "pred" and bb.pooler.rope and bb.pooler.pos.rope is bb.pos_enc
    vit.spec, vit.pooler = dataclasses.replace(spec, readout="pred"), pred.eval()
    with torch.no_grad():
        x = torch.randn(2, 3, size, size + 8)
        assert torch.equal(bb(x)["cls"], vit.eval()(x)["cls"])
    bad = tmp_path / "bad.pt"
    torch.save({"config": {**cfg, "ca": {**JEPA, "pred_pos": "sincos"}}, "teacher": teacher}, bad)
    with pytest.raises(ValueError, match="組"):
        load_teacher(bad, torch.device("cpu"))


# ---------------------------------------------------------------------------- 6. 設定


def test_pred_pos_pairing():
    assert pred_pos_of({"pred_pos": "rope2d"}, "rope2d") == "rope2d"
    assert pred_pos_of({"pred_pos": "sincos"}, "learned") == "sincos"
    for j, pos in (({}, "learned"), ({"pred_pos": "capi_rope"}, "rope2d"), ({"pred_pos": "rope2d"}, "learned"), ({"pred_pos": "sincos"}, "rope2d"),
                   ({"pred_pos": "encoder"}, "rope2d"), ({}, "rope2d"), ({"pred_pos": "rope"}, "learned"),
                   ({"pred_pos": "rope2d"}, "capi_rope"),
                   ({"pred_pos": "sincos"}, "rope")):
        with pytest.raises(ValueError):
            pred_pos_of(j, pos)


ROPE_SET = ("model.pos=rope2d", "model.rope_max_freq=7.0", "model.rope_min_freq=7.0e-4", "model.rope_register_coords=edge",
        "model.rope_scale_reg_to_visible=true", "ca.pred_pos=rope2d")


def _rope_cfg(**over):
    cfg = _load("ca-d-s12-227m.yaml", overrides=ROPE_SET)
    for k, v in over.items():
        sec, key = k.split(".")
        cfg[sec][key] = v
    return cfg


@pytest.mark.parametrize("over", [
    {"ca.pred_pos": "sincos"}, {"ca.pred_pos": "encoder"}, {"ca.pred_pos": None},
    {"model.pos": "learned"}, {"model.rope_max_freq": None}, {"model.rope_min_freq": None},
    {"model.rope_register_coords": None}, {"model.rope_scale_reg_to_visible": None},
    {"ca.pred_pos_grad": True}, {"ca.pred_pos_grad": False}, {"ca.pred_pos_mem": True}, {"ca.pred_pos_mem": False},
])
def test_check_capi_config_rejects_bad_rope(over):
    from pathssl.train.jepa import check_capi_config

    cfg = _rope_cfg(**over)
    with pytest.raises((SystemExit, ValueError)):
        check_capi_config(cfg, spec_from_dict(cfg["model"]))
