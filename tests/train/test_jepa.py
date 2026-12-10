"""I-JEPA の系譜の部品: 隠し方，予測器，潜在の回帰，VICReg の項，CAPI のクラスタリング．"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pathssl.ssl.cross_pos import cross_pos
from pathssl.backbone import ViTSpec, build_vit
from pathssl.ssl import (
    CrossPredictor, OnlineClustering, Predictor, cluster_prediction_loss, gather_tokens,
    inverse_block_masks, latent_regression_loss, multiblock_masks, stack_layers, variance_covariance_loss,
)

# ---------------------------------------------------------------------- 隠し方


def test_multiblock_masks_counts_disjoint_and_seeded():
    ctx, tgt = multiblock_masks(np.random.default_rng(0), 64)
    assert ctx.dtype == np.int64 and tgt.dtype == np.int64
    assert ctx.ndim == 2 and tgt.shape[:2] == (64, 4)
    assert ctx.shape[1] >= 20 and ctx.max() < 196 and tgt.max() < 196
    for c, ts in zip(ctx, tgt):
        assert len(np.unique(c)) == len(c) and (np.diff(c) > 0).all()
        assert not np.isin(c, ts.reshape(-1)).any()
        for t in ts:
            assert len(np.unique(t)) == len(t)
    ctx2, tgt2 = multiblock_masks(np.random.default_rng(0), 64)
    assert np.array_equal(ctx, ctx2) and np.array_equal(tgt, tgt2)
    ctx3, _ = multiblock_masks(np.random.default_rng(1), 64)
    assert ctx3.shape != ctx.shape or not np.array_equal(ctx, ctx3)


def test_multiblock_target_area_and_aspect():
    rng = np.random.default_rng(0)
    areas, aspects = [], []
    for _ in range(500):
        _, tgt = multiblock_masks(rng, 1, n_targets=1)  # 1 枚・1 個なら切り詰めない
        t = tgt[0, 0]
        r, c = t // 14, t % 14
        h, w = r.max() - r.min() + 1, c.max() - c.min() + 1
        assert h * w == len(t)  # 長方形
        areas.append(len(t) / 196)
        aspects.append(h / w)
    areas = np.array(areas)
    assert 0.14 <= areas.min() and areas.max() <= 0.22
    assert 0.165 < areas.mean() < 0.185
    assert 0.6 <= min(aspects) and max(aspects) <= 1.8


def test_multiblock_context_lower_bound():
    with pytest.raises(RuntimeError):
        multiblock_masks(np.random.default_rng(0), 1, grid=4, min_context=1.0, max_tries=5)
    ctx, tgt = multiblock_masks(np.random.default_rng(0), 8, grid=4, min_context=0.1)
    assert ctx.shape[1] >= 2 and tgt.shape[:2] == (8, 4)


def test_inverse_block_masks_ratio_roll_and_seeded():
    vis, hid = inverse_block_masks(np.random.default_rng(0), 2000, mask_ratio=0.65)
    assert vis.dtype == np.int64 and hid.dtype == np.int64
    assert vis.shape == (2000, 69) and hid.shape == (2000, 127)
    assert abs(vis.shape[1] / 196 - 0.35) < 0.01
    both = np.concatenate([vis, hid], axis=1)
    assert (np.sort(both, axis=1) == np.arange(196)).all()
    assert (np.diff(vis, axis=1) > 0).all()
    assert (np.diff(hid, axis=1) < 0).any(axis=1).mean() > 0.99  # 隠す番号は無作為な順
    freq = np.bincount(vis.reshape(-1), minlength=196) / 2000  # roll でどの位置も同じ確率で見える
    assert np.abs(freq - 0.35).max() < 0.06
    vis2, hid2 = inverse_block_masks(np.random.default_rng(0), 2000, mask_ratio=0.65)
    assert np.array_equal(vis, vis2) and np.array_equal(hid, hid2)


def test_inverse_block_visible_region_is_one_rolled_rectangle():
    vis, _ = inverse_block_masks(np.random.default_rng(3), 50, grid=14, mask_ratio=0.65)
    for v in vis:
        m = np.zeros(196, dtype=bool)
        m[v] = True
        m = m.reshape(14, 14)
        rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        # 巡回シフトを戻すと，左上に詰めた長方形（最後の行だけ右の端が欠ける）になる
        r0 = rows[0] if len(rows) == 14 else next(r for r in rows if (r - 1) % 14 not in rows)
        c0 = cols[0] if len(cols) == 14 else next(c for c in cols if (c - 1) % 14 not in cols)
        u = np.roll(m, (-r0, -c0), axis=(0, 1))
        h, w = u.any(1).sum(), u.any(0).sum()
        flat = u[:h, :w].reshape(-1)
        assert flat.sum() == 69 and flat[:69].all()


# ---------------------------------------------------------------------- 予測器


def _idx(b, n, k, g):
    return torch.stack([torch.randperm(n, generator=g)[:k] for _ in range(b)])


def test_predictor_shapes_targets_batched_and_gradients():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    p = Predictor(enc_dim=32, dim=16, depth=2, heads=2, grid=6)
    ctx = torch.randn(2, 10, 32, requires_grad=True)
    prefix = torch.randn(2, 3, 32, requires_grad=True)
    ctx_idx = _idx(2, 36, 10, g)
    tgt_idx = torch.stack([_idx(3, 36, 5, g) for _ in range(2)])  # (B, T, Nt)
    out, ctx_out = p(ctx, ctx_idx, tgt_idx, prefix=prefix, return_context=True)
    assert out.shape == (2, 3, 5, 32) and ctx_out.shape == (2, 3, 10, 32)
    for t in range(3):  # T 個をまとめて通すのは，目標ごとに通すのと同じ
        single = p(ctx, ctx_idx, tgt_idx[:, t], prefix=prefix)
        assert single.shape == (2, 5, 32)
        assert torch.allclose(single, out[:, t], atol=1e-5)
    other = p(ctx, ctx_idx, (tgt_idx[:, 0] + 1) % 36, prefix=prefix)
    assert not torch.allclose(other, out[:, 0], atol=1e-3)  # 予測する位置で出力が変わる
    out.square().mean().backward()
    assert ctx.grad.abs().sum() > 0 and prefix.grad.abs().sum() > 0
    assert p.mask_token.grad.abs().sum() > 0 and all(q.grad is not None for q in p.blocks.parameters())


def test_predictor_checkpointing_gives_same_gradients():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    p = Predictor(enc_dim=32, dim=16, depth=2, heads=2, grid=6)
    ctx = torch.randn(2, 10, 32)
    ctx_idx, tgt_idx = _idx(2, 36, 10, g), _idx(2, 36, 5, g)
    grads = []
    for on in (False, True):
        p.zero_grad()
        p.checkpointing = on
        p(ctx, ctx_idx, tgt_idx).square().mean().backward()
        grads.append([q.grad.clone() for q in p.parameters() if q.grad is not None])
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(*grads))


def test_predictor_multi_layer_input_and_output():
    g = torch.Generator().manual_seed(0)
    p = Predictor(enc_dim=32, dim=16, depth=1, heads=2, grid=6, n_layers_in=4, n_layers_out=4)
    assert isinstance(p.embed, torch.nn.Sequential)
    layers = [torch.randn(2, 3 + 10, 32) for _ in range(4)]  # ブロックの出力 (B, 1 + R + K, D)
    feat = stack_layers(layers)
    assert feat.shape == (2, 13, 128)
    assert torch.allclose(feat[..., 32:64].mean(-1), torch.zeros(2, 13), atol=1e-5)
    out = p(feat[:, 3:], _idx(2, 36, 10, g), _idx(2, 36, 7, g), prefix=feat[:, :3])
    assert out.shape == (2, 7, 128)


def test_cross_predictor_shapes_independent_queries_and_gradients():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    p = CrossPredictor(enc_dim=32, dim=16, depth=2, heads=2, grid=6, n_out=10, pos=cross_pos("sincos", 16, 32, 6))
    mem = torch.randn(2, 8, 32, requires_grad=True)
    mem_idx = _idx(2, 36, 8, g)
    prefix = torch.randn(2, 3, 32)
    tgt = _idx(2, 36, 7, g)
    out = p(mem, tgt, mem_idx=mem_idx, prefix=prefix)
    assert out.shape == (2, 7, 10)
    part = p(mem, tgt[:, 2:5], mem_idx=mem_idx, prefix=prefix)  # query どうしは見ない
    assert torch.allclose(part, out[:, 2:5], atol=1e-5)
    assert p(mem, tgt.view(2, 7, 1), mem_idx=mem_idx, prefix=prefix).shape == (2, 7, 1, 10)
    out.logsumexp(-1).mean().backward()
    assert mem.grad.abs().sum() > 0 and p.mask_token.grad.abs().sum() > 0


def test_gather_tokens():
    x = torch.arange(2 * 5 * 3, dtype=torch.float32).view(2, 5, 3)
    idx = torch.tensor([[[4, 0]], [[1, 1]]])
    out = gather_tokens(x, idx)
    assert out.shape == (2, 1, 2, 3)
    assert torch.equal(out[0, 0, 0], x[0, 4]) and torch.equal(out[1, 0, 1], x[1, 1])


def test_jepa_step_with_small_vit():
    torch.manual_seed(0)
    vit = build_vit(ViTSpec(width=32, depth=2, heads=2, img_size=64, registers=2))
    pred = Predictor(enc_dim=32, dim=16, depth=1, heads=2, grid=4)
    ctx_np, tgt_np = multiblock_masks(np.random.default_rng(0), 3, grid=4)
    ctx_idx, tgt_idx = torch.from_numpy(ctx_np), torch.from_numpy(tgt_np)
    x = torch.randn(3, 3, 64, 64)
    with torch.no_grad():
        target = gather_tokens(vit(x)["patch"], tgt_idx)
    out = vit(x)  # encoder の keep の代わりに，全パッチの出力から context の位置をとる
    p = pred(gather_tokens(out["patch"], ctx_idx), ctx_idx, tgt_idx,
             prefix=torch.cat([out["cls"][:, None], out["reg"]], dim=1))
    loss = latent_regression_loss(p, target, per_image=True)
    assert loss.shape == (3,)
    loss.mean().backward()
    assert vit.patch_embed.weight.grad.abs().sum() > 0 and pred.head.weight.grad.abs().sum() > 0


# ---------------------------------------------------------------------- 損失


def test_latent_regression_loss_values_and_no_target_gradient():
    target = torch.tensor([[[1.0, 3.0]], [[0.0, -4.0]]], requires_grad=True)  # LN で (−1, 1) と (1, −1)
    pred = torch.zeros(2, 1, 2, requires_grad=True)
    l2 = latent_regression_loss(pred, target)
    assert l2.item() == pytest.approx(1.0, abs=1e-4)
    assert latent_regression_loss(pred.detach(), target, kind="l1").item() == pytest.approx(1.0, abs=1e-4)
    exact = torch.tensor([[[-1.0, 1.0]], [[1.0, -1.0]]])
    assert float(latent_regression_loss(exact, target)) == pytest.approx(0.0, abs=1e-6)
    near = exact + torch.tensor([[[0.5, 0.5]], [[0.0, 0.0]]])
    per = latent_regression_loss(near, target, per_image=True)
    assert per.shape == (2,) and float(per[0]) == pytest.approx(0.25, abs=1e-4) and float(per[1]) < 1e-6
    l2.backward()
    assert target.grad is None and pred.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        latent_regression_loss(pred, target, kind="huber")


def test_latent_regression_loss_normalizes_each_layer():
    torch.manual_seed(0)
    a, b = torch.randn(4, 6, 8), torch.randn(4, 6, 8)
    target = torch.cat([a, 100 * b + 7], dim=-1)  # 2 層ぶん（スケールが違う）
    pred = torch.cat([F.layer_norm(a, (8,), eps=1e-6), F.layer_norm(b, (8,), eps=1e-6)], dim=-1)
    assert float(latent_regression_loss(pred, target, n_layers=2)) < 1e-6
    assert float(latent_regression_loss(pred, target, n_layers=1)) > 0.1
    with pytest.raises(ValueError):
        latent_regression_loss(pred, target, n_layers=3)


def test_variance_covariance_loss():
    torch.manual_seed(0)
    v, c = variance_covariance_loss(torch.randn(8192, 16))
    assert float(v) < 0.02 and float(c) < 0.01
    x = torch.randn(4096, 1)
    v1, c1 = variance_covariance_loss(x.expand(-1, 16))  # 全次元が 1 つの方向に潰れた
    assert float(v1) < 0.03 and float(c1) > 10
    v2, c2 = variance_covariance_loss(1e-3 * torch.randn(4096, 16))  # 1 点に潰れた
    assert float(v2) > 0.9
    z = torch.randn(4, 50, 16, requires_grad=True)  # (B, N, D) は B × N 個の標本
    v3, c3 = variance_covariance_loss(z, gamma=2.0)
    (v3 + c3).backward()
    assert v3.item() > 0.5 and z.grad.abs().sum() > 0


def test_online_clustering_per_position_uniform_and_centroid_only_gradient():
    torch.manual_seed(0)
    b, n, d, k = 256, 5, 16, 8
    tokens = (3 * torch.randn(1, n, d) + 0.3 * torch.randn(b, n, d)).requires_grad_(True)  # 位置に強く依存する
    oc = OnlineClustering(d, k, sinkhorn_iters=3)
    q, loss = oc.assign(tokens)
    assert q.shape == (b, n, k) and not q.requires_grad
    assert torch.allclose(q.sum(-1), torch.ones(b, n), atol=1e-5)
    col = q.sum(0) / (b / k)  # 位置ごとに，クラスタの上でほぼ一様（3 回の反復なので厳密ではない）
    assert (col - 1).abs().max() < 0.1
    plain = torch.softmax(oc.logits(tokens.detach()) / 0.06, -1)
    assert (plain.sum(0) / (b / k) - 1).abs().max() > 1  # Sinkhorn がなければ位置ごとに偏る
    loss.backward()
    assert tokens.grad is None and oc.centroids.grad.abs().sum() > 0 and oc.bias.grad.abs().sum() > 0
    ref = F.normalize(tokens.detach(), dim=-1) @ oc.centroids.detach().T + oc.bias.detach()  # 式 1 ＋ bias（C は正規化しない）
    k_soft = F.log_softmax(ref / 0.12, -1)
    assert loss.item() == pytest.approx(float(-(q * k_soft).sum(-1).mean()), rel=1e-4)


def test_online_clustering_keeps_cluster_structure():
    torch.manual_seed(0)
    b, n, d, k = 128, 3, 16, 8
    oc = OnlineClustering(d, k)
    with torch.no_grad():
        oc.centroids.copy_(F.normalize(torch.randn(k, d), dim=-1))
    labels = torch.stack([torch.randperm(b) % k for _ in range(n)], dim=1)  # 位置ごとに各クラスタ b / k 個
    tokens = oc.centroids.detach()[labels] + 0.1 * torch.randn(b, n, d)
    q, _ = oc.assign(tokens)
    assert (q.argmax(-1) == labels).float().mean() > 0.95
    assert q.max(-1).values.mean() > 0.5  # 一様な割り当てに潰れてはいない


def test_cluster_prediction_loss_matches_reference():
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True)
    a = torch.softmax(torch.randn(2, 3, 8, dtype=torch.float64), -1)
    got = cluster_prediction_loss(logits, a, temp=0.12)
    ref = -(a * F.log_softmax(logits / 0.12, -1)).sum(-1).mean(1)
    assert got.shape == (2,) and torch.allclose(got.double(), ref, rtol=1e-5)
    g1, = torch.autograd.grad(got.sum(), logits)
    g2, = torch.autograd.grad(ref.sum(), logits)
    assert torch.allclose(g1, g2, rtol=1e-5, atol=1e-8)


