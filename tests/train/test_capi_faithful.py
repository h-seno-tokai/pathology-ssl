"""CAPI の論文と公開コードに合わせた CAPI 型の学習（CA）の試験: backbone の切り替え（``model.capi``），stochastic depth，
位置の組ごとの Sinkhorn-Knopp，teacher を先に処理する 1 回の更新（勾配の蓄積と一括の一致），最適化の設定．"""
from __future__ import annotations

import math
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from pathssl.backbone import CAPI_LAYOUT
from pathssl.backbone import MoEFFN, ViTSpec, build_vit
from pathssl.nn.norm import RMS_EPS
from pathssl.ssl import L2NormLinear, OnlineClustering, capi_predictor, position_groups, position_information
from pathssl.ssl.losses import soft_cross_entropy
from pathssl.train.trainer import Schedules, optimizer_groups
from tests.support.trainers import capi_method_stub, make_trainer, patch_jepa, synthetic

REPO = Path(__file__).resolve().parents[2]
SMALL = dict(width=32, depth=2, heads=2, img_size=64, registers=4)
SPEC = ViTSpec(**SMALL)  # 学習する絶対位置の backbone（predictor の位置の解釈）


def _load(*files: str, overrides=()):
    from tests.support.trainers import load_cfg

    return load_cfg(*files, overrides=overrides)


# ---------------------------------------------------------------------------- backbone


def test_default_backbone_keeps_layout():
    """切り替えを切ると，今までどおり CLS，iBOT の隠し用のトークン，LayerScale，bias，LayerNorm を持つ．"""
    vit = build_vit(ViTSpec(**SMALL, moe_blocks=(1,)))
    names = dict(vit.named_parameters())
    assert {"cls_token", "mask_token", "pos_embed", "register_tokens"} <= set(names)
    assert names["pos_embed"].shape == (1, 1 + 16, 32)
    assert "blocks.0.ls1.gamma" in names and "blocks.0.attn.qkv.bias" in names and "norm.bias" in names
    assert not any(isinstance(m, nn.RMSNorm) for m in vit.modules())
    assert vit.spec.n_prefix == 1 + 4
    out = vit(torch.randn(2, 3, 64, 64))
    assert torch.equal(out["cls"], out["cls_token"]) and torch.equal(out["prefix"][:, 1:], out["reg"])


def test_capi_backbone_has_no_bias_layerscale_cls():
    torch.manual_seed(0)
    vit = build_vit(ViTSpec(**SMALL, moe_blocks=(1,), **CAPI_LAYOUT, readout="mean"))
    names = dict(vit.named_parameters())
    assert [n for n in names if n.endswith("bias")] == ["patch_embed.bias"]  # CAPI も畳み込みの bias は持つ
    assert not any("gamma" in n for n in names)
    assert "cls_token" not in names and "mask_token" not in names
    assert names["pos_embed"].shape == (1, 16, 32)
    assert not any(isinstance(m, nn.LayerNorm) for m in vit.modules())
    norms = [m for m in vit.modules() if isinstance(m, nn.RMSNorm)]
    assert norms and all(m.eps == RMS_EPS for m in norms)
    assert vit.norm.weight is None  # 最後の正規化は重みを持たない
    moe = vit.blocks[1].ffn
    assert isinstance(moe, MoEFFN) and not any(n.endswith("bias") for n, _ in moe.named_parameters())
    assert vit.spec.n_prefix == 4
    keep = torch.arange(6).expand(2, -1)
    out = vit(torch.randn(2, 3, 64, 64), keep=keep)
    assert "cls_token" not in out and out["prefix"].shape == (2, 4, 32) and out["patch"].shape == (2, 6, 32)
    assert torch.allclose(out["cls"], out["patch"].mean(1))
    with pytest.raises(ValueError):
        build_vit(ViTSpec(**SMALL, **CAPI_LAYOUT))  # CLS がないので readout cls は使えない
    with pytest.raises(ValueError):
        vit(torch.randn(2, 3, 64, 64), mask=torch.zeros(2, 16, dtype=torch.bool))


def test_capi_init_is_xavier_per_projection():
    torch.manual_seed(0)
    d = 32
    vit = build_vit(ViTSpec(**SMALL, moe_blocks=(1,), **CAPI_LAYOUT, readout="mean"))
    bound = math.sqrt(6 / (d + d))  # q，k，v の 1 つずつ（d × d）の xavier_uniform
    w = vit.blocks[0].attn.qkv.weight
    assert w.abs().max() <= bound and w.abs().max() > 0.9 * bound
    fc1 = vit.blocks[0].ffn.fc1.weight
    assert fc1.abs().max() <= math.sqrt(6 / (d + 4 * d))
    w1 = vit.blocks[1].ffn.w1  # エキスパートは 1 個ごと（幅 → 中間）
    b1 = math.sqrt(6 / (d + w1.shape[2]))
    assert w1.abs().max() <= b1 and w1.abs().max() > 0.9 * b1
    pe = vit.patch_embed.weight
    assert pe.abs().max() <= math.sqrt(6 / (d + pe[0].numel()))
    assert vit.register_tokens.std() > 0.01  # 標準偏差 0.02（既定は 1e-6）


def test_capi_predictor_matches_public_layout():
    torch.manual_seed(0)
    j = {"pred_dim": 32, "pred_depth": 2, "pred_heads": 2, "n_clusters": 16, "pred_pos": "sincos"}
    p = capi_predictor(32, 4, j, capi=True, spec=SPEC)
    names = dict(p.named_parameters())
    assert not any(n.endswith("bias") for n in names)
    assert isinstance(p.head, L2NormLinear) and p.head.last_layer.weight_g.requires_grad
    assert isinstance(p.blocks[0].norm_kv, nn.Identity) and isinstance(p.blocks[0].norm_q, nn.RMSNorm)
    assert p.norm.weight is None
    mem, prefix = torch.randn(3, 5, 32), torch.randn(3, 4, 32)
    idx = torch.stack([torch.randperm(16)[:5] for _ in range(3)])
    tgt = torch.stack([torch.randperm(16)[:2] for _ in range(3)])
    logits = p(mem, tgt, mem_idx=idx, prefix=prefix)
    with torch.no_grad():
        p.head.last_layer.weight_g.mul_(2.0)  # g を学習する（logit は g に比例する）
    assert torch.allclose(p(mem, tgt, mem_idx=idx, prefix=prefix), 2 * logits, atol=1e-5)
    # 束ねる表現は最初のブロックの後に重みのない RMSNorm をかけた平均
    patch = torch.randn(3, 16, 32)
    mem2 = torch.cat([prefix, patch + p.pos.mem_pos_embed[None]], dim=1)
    q = p.blocks[0]((p.mask_token + p.pos.pos_embed[None]).expand(3, -1, -1), mem2)
    assert torch.allclose(p.pool(prefix, patch), F.rms_norm(q, (32,), eps=RMS_EPS).mean(1), atol=1e-5)
    # 既定（capi でない）の形
    p0 = capi_predictor(32, 4, j, spec=SPEC)
    assert isinstance(p0.head, nn.Linear) and p0.head.bias is not None and isinstance(p0.blocks[0].norm_kv, nn.LayerNorm)


def test_drop_path_skips_rows_and_moe_records():
    torch.manual_seed(0)
    spec = ViTSpec(**SMALL, moe_blocks=(0, 1), **CAPI_LAYOUT, readout="mean", drop_path=0.5)
    vit = build_vit(spec)
    x = torch.randn(4, 3, 64, 64)
    vit.set_route_recording(True)
    vit.train()
    vit(x)
    for _, m in vit.moe_layers():
        assert [r.tokens for r in m.records] == [2 * (4 + 16)]  # 4 枚のうち 2 枚だけを FFN に通す
        assert all(r.rows is not None and r.rows.numel() == 2 for r in m.records)
    vit.set_route_recording(False)
    with torch.no_grad():  # 勾配を計算しない forward（teacher，評価）では飛ばさない
        a = vit(x)["patch"]
    ref = build_vit(ViTSpec(**SMALL, moe_blocks=(0, 1), **CAPI_LAYOUT, readout="mean"))
    ref.load_state_dict(vit.state_dict())
    with torch.no_grad():
        assert torch.allclose(a, ref(x)["patch"], atol=1e-6)
    vit.eval()
    assert torch.allclose(vit(x)["patch"], a, atol=1e-6)
    p = capi_predictor(32, 4, {"pred_dim": 32, "pred_depth": 2, "pred_heads": 2, "n_clusters": 16, "pred_pos": "sincos"}, capi=True,
                       drop_path=0.5, spec=SPEC)
    out = p(torch.randn(4, 5, 32), torch.randint(0, 16, (4, 2)), mem_idx=torch.randint(0, 16, (4, 5)))
    out.sum().backward()
    assert out.shape == (4, 2, 16)


def test_drop_path_residual_scaling():
    from pathssl.nn.droppath import drop_residual

    torch.manual_seed(0)
    x = torch.randn(10, 3, 4)
    got = drop_residual(x, lambda h, rows: torch.ones_like(h), 0.2)
    added = (got - x)[:, 0, 0]
    n_keep = int(10 * 0.8)
    assert (added != 0).sum() == n_keep and torch.allclose(added[added != 0], torch.full((n_keep,), 10 / n_keep))


# ---------------------------------------------------------------------------- 位置の組ごとの Sinkhorn-Knopp


def _clustering(dim=8, k=12, iters=3):
    torch.manual_seed(0)
    oc = OnlineClustering(dim, k, sinkhorn_iters=iters)
    with torch.no_grad():
        oc.bias.copy_(torch.randn(k))
    return oc


def _grads(oc):
    return [p.grad.clone() for p in oc.parameters()]


def test_groups_of_one_position_match_positionwise():
    """組の数 = 位置の数なら，今の位置ごとの Sinkhorn-Knopp と同じ割り当て，損失，勾配，位置の情報量になる．"""
    oc = _clustering()
    b, n = 20, 9
    tokens = torch.randn(b, n, 8)
    query = torch.stack([torch.randperm(n)[:3] for _ in range(b)])
    q_ref, loss_ref = oc.assign(tokens)
    loss_ref.backward()
    g_ref = _grads(oc)
    oc.zero_grad()
    groups = position_groups(n, n)
    res = oc.assign_grouped(tokens, groups, query, stats=True, generator=torch.Generator().manual_seed(3))
    torch.testing.assert_close(res["targets"], torch.stack([q_ref[i, query[i]] for i in range(b)]))
    torch.testing.assert_close(res["loss"], loss_ref.detach())
    for a, g in zip(_grads(oc), g_ref):
        torch.testing.assert_close(a, g)
    mi, mi0 = position_information(q_ref, torch.Generator().manual_seed(3), chunk_bytes=2 ** 40)
    torch.testing.assert_close(res["pos_mi"], mi)
    torch.testing.assert_close(res["pos_mi_shuffled"], mi0)
    assert res["clusters_used"] == (torch.bincount(q_ref.argmax(-1).flatten(), minlength=12) > 0).sum()


def test_one_group_is_standard_sinkhorn():
    oc = _clustering()
    b, n = 6, 9
    tokens = torch.randn(b, n, 8)
    res = oc.assign_grouped(tokens, position_groups(n, 1), torch.arange(n).expand(b, -1))
    ref = oc.sinkhorn(oc.logits(tokens).reshape(b * n, 1, -1)).view(b, n, -1)  # 全トークンをまとめて均す
    torch.testing.assert_close(res["targets"], ref)


def test_grouped_usage_is_uniform_within_each_group():
    """組の中で各プロトタイプの使われ方が一様に近づく（回数を増やすと一様に収束し，3 回でも均さない場合より一様）．"""
    b, n, g = 64, 12, 3

    def spread(iters: int) -> float:
        torch.manual_seed(0)
        oc = OnlineClustering(16, 32, sinkhorn_iters=iters)
        tokens = torch.randn(b, n, 16) + 2.0 * torch.randn(1, n, 16)  # 位置ごとに偏りがある
        groups = position_groups(n, g, torch.Generator().manual_seed(0))
        res = oc.assign_grouped(tokens, groups, torch.arange(n).expand(b, -1))
        worst = 0.0
        for pos in groups:
            use = res["targets"][:, pos].sum((0, 1))  # 組の中のプロトタイプごとの使われ方
            worst = max(worst, float((use / (b * (n // g) / 32) - 1).abs().max()))
        return worst

    assert spread(200) < 0.02
    assert spread(3) < 0.6 * spread(0)


def test_grouped_centroid_gradient_matches_one_shot():
    """組ごとに分けて足し込んだ重心の損失の勾配が，同じ割り当てで全トークンを一度に計算した勾配と同じ．"""
    oc = _clustering()
    b, n = 10, 12
    tokens = torch.randn(b, n, 8)
    groups = position_groups(n, 3, torch.Generator().manual_seed(1))
    res = oc.assign_grouped(tokens, groups, torch.arange(n).expand(b, -1))
    g_grouped = _grads(oc)
    oc.zero_grad()
    logits = oc.logits(tokens)  # (B, N, K)
    loss = soft_cross_entropy(logits.reshape(-1, 12), res["targets"].reshape(-1, 12), oc.temp_student).mean()
    loss.backward()
    torch.testing.assert_close(res["loss"], loss.detach())
    for a, g in zip(g_grouped, _grads(oc)):
        torch.testing.assert_close(a, g)


def test_position_groups():
    g = position_groups(196, 7, torch.Generator().manual_seed(5))
    assert g.shape == (7, 28) and torch.equal(g.flatten().sort().values, torch.arange(196))
    assert torch.equal(g, position_groups(196, 7, torch.Generator().manual_seed(5)))  # 種が同じなら同じ組分け
    assert not torch.equal(g, position_groups(196, 7, torch.Generator().manual_seed(6)))
    assert torch.equal(position_groups(196, 196).flatten(), torch.arange(196))
    with pytest.raises(ValueError):
        position_groups(196, 5)


def test_trainer_groups_depend_only_on_step(monkeypatch):
    """組分けの種は更新の番号だけから作る（GPU の番号と勾配を蓄積する回によらない）．"""

    class Stop(Exception):
        pass

    seen = []

    def spy(n, g, gen):
        seen.append(torch.randperm(n, generator=gen))
        raise Stop

    patch_jepa(monkeypatch, "position_groups", spy)
    patch_jepa(monkeypatch, "single_view", lambda img, aug, gen, color: (img.float(), img.float()))
    batch = {"img": torch.zeros(2, 3, 4, 4, dtype=torch.uint8), "vis": torch.zeros(2, 69, dtype=torch.long),
             "hid": torch.zeros(2, 127, dtype=torch.long)}
    for rank, step, accum in ((0, 3, 1), (1, 3, 1), (0, 3, 2), (0, 4, 1)):
        m = capi_method_stub(seed=0, rank=rank, world=2, aug=None, teacher_backbone=_FakeBackbone(),
                             cfg={"ca": {"color_context": False, "sk_groups": 7}, "query": {"ratio": 0.05}},
                             spec=ViTSpec(registers=16, **CAPI_LAYOUT, readout="mean"))
        with pytest.raises(Stop):
            m.steps([batch] * accum, step, False, [])
    assert torch.equal(seen[0], seen[1]) and torch.equal(seen[0], seen[2]) and not torch.equal(seen[0], seen[3])


class _FakeBackbone:
    def set_route_recording(self, *a, **k):
        pass

    def __call__(self, x):
        return {"patch": torch.zeros(x.shape[0], 196, 4)}


def _dp_worker(rank: int, world: int, path: str, tokens, query, groups, out_dir: str):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=world)
    oc = _clustering()
    b = tokens.shape[0] // world
    sl = slice(rank * b, (rank + 1) * b)
    res = oc.assign_grouped(tokens[sl], groups, query[sl], stats=True, generator=torch.Generator().manual_seed(rank))
    torch.save({"targets": res["targets"], "grads": _grads(oc), "pos_mi": res["pos_mi"]},
               os.path.join(out_dir, f"r{rank}.pt"))
    dist.destroy_process_group()


@pytest.mark.dist
def test_data_parallel_matches_single_process(tmp_path):
    """データ並列（2 プロセス）で半分ずつ持っても，組ごとの Sinkhorn-Knopp は全画像を 1 か所で処理したときと同じ．"""
    import torch.multiprocessing as mp

    torch.manual_seed(0)
    b, n = 16, 12
    tokens = torch.randn(b, n, 8)
    query = torch.stack([torch.randperm(n)[:4] for _ in range(b)])
    groups = position_groups(n, 3, torch.Generator().manual_seed(2))
    mp.spawn(_dp_worker, args=(2, str(tmp_path / "init"), tokens, query, groups, str(tmp_path)), nprocs=2)
    oc = _clustering()
    res = oc.assign_grouped(tokens, groups, query, stats=True)
    got = [torch.load(tmp_path / f"r{r}.pt") for r in range(2)]
    torch.testing.assert_close(torch.cat([g["targets"] for g in got]), res["targets"])
    for i, ref in enumerate(_grads(oc)):  # 各 GPU の勾配はその GPU のトークンの平均．GPU の間の平均が全体の勾配
        torch.testing.assert_close((got[0]["grads"][i] + got[1]["grads"][i]) / 2, ref)
    torch.testing.assert_close(got[0]["pos_mi"], res["pos_mi"])


# ---------------------------------------------------------------------------- 最適化


def test_truncated_cosine_and_teacher_momentum():
    s = Schedules(total=110, lr=5e-4, min_lr=0.0, warmup=10, wd=(0.025, 0.025), ema=(0.5, 0.5), temp=(0.04, 0.07),
                  temp_warmup=0, freeze_last=0, ema_shape="lr", lr_truncate=0.8, ema_lr_scale=4.0, ema_lr_power=1 / 16)
    assert s.at(0)["lr"] == 0.0 and s.at(0)["ema"] == 1.0  # warmup は 0 から．teacher は動かない
    assert s.at(10)["lr"] == pytest.approx(5e-4)
    assert s.at(10)["ema"] == pytest.approx(0.99987, abs=1e-5)
    assert s.at(10)["ema"] == pytest.approx((1 - 2e-3) ** (1 / 16))  # CAPI（学習率 2e-3）の 1 − 学習率 の 1/16 乗
    end = 5e-4 * 0.5 * (1 + math.cos(math.pi * 0.8))
    assert s.at(110)["lr"] == pytest.approx(end) and s.at(60)["lr"] == pytest.approx(5e-4 * 0.5 * (1 + math.cos(0.4 * math.pi)))
    for step in (20, 60, 100):
        v = s.at(step)
        assert v["ema"] == pytest.approx((1 - 4 * v["lr"]) ** (1 / 16))
    plain = Schedules(total=110, lr=5e-4, min_lr=0.0, warmup=10, wd=(0, 0), ema=(0.5, 0.5), temp=(0, 0),
                      temp_warmup=0, freeze_last=0, ema_shape="lr")
    assert plain.at(110)["lr"] == pytest.approx(0.0) and plain.at(30)["ema"] == pytest.approx(1 - plain.at(30)["lr"])


def test_capi_weight_decay_rule():
    named = [(n, nn.Parameter(torch.zeros(s))) for n, s in [
        ("backbone.pos_embed", (1, 4, 2)), ("backbone.register_tokens", (1, 2, 2)),
        ("backbone.patch_embed.weight", (2, 3)), ("backbone.patch_embed.bias", (2,)),
        ("backbone.blocks.0.norm1.weight", (2,)), ("backbone.blocks.0.attn.qkv.weight", (6, 2)),
        ("predictor.head.last_layer.weight_g", (4, 1)), ("clustering.centroids", (4, 2)), ("clustering.bias", (4,))]]
    o = {"wd_rule": "capi", "norm_wd_scale": 0.1}
    groups, modes, lr_s, wd_s = optimizer_groups(named, o, {"clustering.": 0.5, "backbone.patch_embed.": 0.2},
                                                 {"clustering.": 0.1})
    of = {id(p): (m, lr, w) for g, m, lr, w in zip(groups, modes, lr_s, wd_s) for p in g["params"]}
    got = {n: of[id(p)] for n, p in named}
    assert got["backbone.pos_embed"][0] == "zero"  # 学習する位置埋め込みにはかけない（CAPI は RoPE）
    assert got["backbone.register_tokens"] == ("sched", 1.0, 1.0)
    assert got["backbone.patch_embed.weight"] == ("sched", 0.2, 1.0) and got["backbone.patch_embed.bias"][0] == "zero"
    assert got["backbone.blocks.0.norm1.weight"] == ("sched", 1.0, 0.1)
    assert got["predictor.head.last_layer.weight_g"] == ("sched", 1.0, 1.0)
    assert got["clustering.centroids"] == ("sched", 0.5, 0.1) and got["clustering.bias"] == ("sched", 0.5, 0.1)
    # 既定の規則は今までと同じ 2 群
    g0, m0, _, w0 = optimizer_groups(named[:6], {})
    assert m0 == ["sched", "zero"] and w0 == [1.0, 0.0]
    with pytest.raises(ValueError):
        optimizer_groups(named, {"wd_rule": "capi"})  # norm_wd_scale がない


# ---------------------------------------------------------------------------- 設定


def test_group_token_count_check():
    from pathssl.backbone import spec_from_dict
    from pathssl.train.jepa import check_capi_config

    cfg = _load("ca-d-s12-227m.yaml", overrides=["optim.batch_size=512"])  # 512 × 28 < 16384
    with pytest.raises(SystemExit, match="プロトタイプの数"):
        check_capi_config(cfg, spec_from_dict(cfg["model"]))
    cfg = _load("ca-d-s12-227m.yaml", overrides=["ca.sk_groups=196"])  # 1,024 × 1 < 16384
    with pytest.raises(SystemExit):
        check_capi_config(cfg, spec_from_dict(cfg["model"]))


# ---------------------------------------------------------------------------- GPU が要る試験


def _fixed_view(img, spec, g, color=True):
    x = img[:, :, 84:308, 84:308].float().div(255.0).sub(0.5)
    return x, x


F32 = ["ca.cluster_dtype=float32", "ca.compile_clustering=false"]  # クラスタリングを既定の計算に戻す


def _trainer(tmp_path: Path, preset: str, accum: int, extra=()):
    cfg = _load("ca-d-s12-227m.yaml", overrides=[
        f"model.preset={preset}", "optim.batch_size=8", f"optim.accum_steps={accum}", "optim.compile=false",
        "ca.n_clusters=64", "optim.warmup=0", "ssl.moe_aux_weight=0.0", *extra])
    dev = torch.device("cuda", 0)
    return make_trainer(cfg, tmp_path, dev)


def _batch(tr, n: int):
    return synthetic(tr, n, 0)


def _split(batch: dict, parts: int) -> list[dict]:
    out = []
    for i in range(parts):
        out.append({k: (v.chunk(parts)[i] if isinstance(v, torch.Tensor) and v.ndim and v.shape[0] == batch["img"].shape[0]
                        else v) for k, v in batch.items()})
    return out


@pytest.mark.gpu
@pytest.mark.parametrize("preset", ["D12", "M12"])
def test_accumulated_update_matches_full_batch(monkeypatch, tmp_path, preset):
    """GPU 1 枚で 4 枚 × 2 回の蓄積と，8 枚を 1 回とで，割り当て，損失，勾配，更新後の重み（student，teacher，重心）が
    一致する．bfloat16 では枚数で行列の積の丸めが変わるので，autocast と TF32 を切り，クラスタリングも float32
    （コンパイルなし）にして比べる（bfloat16 とコンパイルの場合は test_capi_speed）．
    Adam の最初の更新は 0 に近い勾配（丸めの大きさ）の符号を ±学習率 にするので，ε を大きくして更新を勾配に連続にし，
    更新の量はテンソルごとのノルムで比べる．"""
    import contextlib

    patch_jepa(monkeypatch, "single_view", _fixed_view)
    monkeypatch.setattr(torch, "autocast", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    seen: dict[str, list] = {"a": [], "b": []}
    orig = OnlineClustering.assign_grouped

    def spy(key):
        def f(self, tokens, groups, query, stats=False, generator=None):
            res = orig(self, tokens, groups, query, stats, generator)
            seen[key].append((groups.clone(), res["targets"].clone(), res["loss"].clone()))
            return res
        return f

    def grads(tr, out):
        step = tr.opt.step

        def f():
            out.update({n: p.grad.detach().clone() for n, p in list(tr.student.named_parameters()) +
                        [(f"clustering.{n}", p) for n, p in tr.algo.clustering.named_parameters()] if p.grad is not None})
            step()
        tr.opt.step = f

    a, b = (_trainer(tmp_path, preset, k, ["optim.eps=1.0e-4", *F32]) for k in (1, 2))
    assert a.sched.lr == pytest.approx(5e-4)  # バッチに比例させない
    assert a.clip is None
    full = _batch(a, 8)
    g_a, g_b = {}, {}
    grads(a, g_a)
    grads(b, g_b)
    monkeypatch.setattr(OnlineClustering, "assign_grouped", spy("a"))
    a.train_step([full])
    monkeypatch.setattr(OnlineClustering, "assign_grouped", spy("b"))
    b.train_step(_split(full, 2))
    (ga, ta, la), (gb, tb, lb) = seen["a"][0], seen["b"][0]
    assert torch.equal(ga, gb)
    torch.testing.assert_close(ta, tb, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(la, lb, rtol=1e-5, atol=1e-6)
    assert g_a.keys() == g_b.keys() and any(k.startswith("clustering.") for k in g_a)
    for k in g_a:
        assert (g_a[k] - g_b[k]).norm() <= 1e-4 * g_a[k].norm() + 1e-9, k
    init = _trainer(tmp_path, preset, 1)
    part = {"student": lambda t: t.student, "teacher": lambda t: t.teacher, "clustering": lambda t: t.algo.clustering}
    for net in ("student", "teacher", "clustering"):
        for (na, pa), (nb, pb), (_, p0) in zip(part[net](a).named_parameters(), part[net](b).named_parameters(),
                                              part[net](init).named_parameters()):
            assert na == nb
            if net == "teacher":  # 1 回の更新の動きは 1e-8 程度で float32 の重みの刻みに近いので，重みそのものを比べる
                torch.testing.assert_close(pa, pb, rtol=0, atol=1e-7)
                continue
            da, db = (pa - p0).double(), (pb - p0).double()  # 更新の量をテンソルごとのノルムで比べる
            assert (da - db).norm() <= 1e-3 * da.norm() + 1e-12, f"{net}.{na}"
    moved = [not torch.equal(p, q) for p, q in zip(a.student.parameters(), init.student.parameters())]
    assert sum(moved) > len(moved) // 2  # 実際に更新された


@pytest.mark.gpu
def test_capi_logs_position_information(monkeypatch, tmp_path):
    """記録の回に，組ごとの Sinkhorn-Knopp でも位置の情報量と使われたクラスタの数を記録する．"""

    patch_jepa(monkeypatch, "single_view", _fixed_view)
    tr = _trainer(tmp_path, "D12", 2)
    added = {}
    tr.rec.add = lambda k, v: added.__setitem__(k, v)
    tr.rec.add_table = lambda k, v: None
    tr.scalar_every = 1
    tr.train_step(_split(_batch(tr, 8), 2))
    for k in ("collapse/pos_mi", "collapse/pos_mi_shuffled", "collapse/pos_mi_excess", "collapse/clusters_used",
              "loss/centroid", "loss/jepa"):
        assert k in added and torch.isfinite(torch.as_tensor(added[k])).all(), k
    assert "grad/clipped" not in added
