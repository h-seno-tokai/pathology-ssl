"""backbone: パラメータ数，MoE の振り分けと負荷の損失，Recurrent Depth の繰り返し．"""

import pytest
import torch
import torch.nn.functional as F

import pathssl.backbone.recurrent as recurrent_module
from pathssl.backbone import PRESETS, MoEFFN, MoESpec, RouteRecord, build_vit, load_balance_loss
PARAMS = {"D12": 21_676_800, "M12": 44_705_280, "R18": 21_972_480, "D18": 32_328_192, "B12": 85_820_928,
          "MR18": 45_000_960, "M12-all": 63_895_680}


@pytest.mark.parametrize("name", list(PARAMS))
def test_parameter_counts(name):
    m = build_vit(PRESETS[name])
    assert sum(p.numel() for p in m.parameters()) == PARAMS[name]


# 大きいプリセットのパラメータ数（期待値．大きいので meta のテンソルで数える）
LARGE_PARAMS = {"DL": 303_355_904, "ML": 630_646_784, "DH": 630_853_120, "MH": 1_312_652_800}


@pytest.mark.parametrize("name", list(LARGE_PARAMS))
def test_large_parameter_counts(name):
    with torch.device("meta"):
        m = build_vit(PRESETS[name])
    assert sum(p.numel() for p in m.parameters()) == LARGE_PARAMS[name]
    spec = PRESETS[name]
    assert spec.moe.expert_hidden * 4 == int(spec.width * spec.mlp_ratio)  # エキスパートは FFN の 4 分の 1 の幅
    if name.startswith("M"):
        assert spec.moe_blocks == tuple(range(1, spec.depth, 2))


def test_moe_matches_per_token_reference():
    torch.manual_seed(0)
    moe = MoEFFN(16, MoESpec(n_experts=5, top_k=2, expert_hidden=8, shared_hidden=8)).double()
    x = torch.randn(3, 7, 16, dtype=torch.float64)
    y = moe(x)
    xf = x.reshape(-1, 16)
    probs = moe.router(xf).softmax(-1)
    ref = moe.shared_fc2(F.gelu(moe.shared_fc1(xf)))
    for t in range(xf.shape[0]):
        v, i = probs[t].topk(2)
        for g, e in zip(v, i):
            ref[t] = ref[t] + g * (F.gelu(xf[t] @ moe.w1[e]) @ moe.w2[e])
    assert torch.allclose(y.reshape(-1, 16), ref, atol=1e-10)


def test_moe_records_top_k_counts():
    moe = MoEFFN(8, MoESpec(n_experts=4, top_k=3, expert_hidden=4, shared_hidden=4))
    moe.records, moe.keep_topi = [], True
    moe(torch.randn(2, 5, 8))
    rec = moe.records[0]
    assert rec.tokens == 10 and int(rec.counts.sum()) == 30 and rec.topi.shape == (2, 5, 3)


def test_balance_loss_is_one_for_uniform_load():
    e, k, t = 16, 3, 160
    rec = RouteRecord(counts=torch.full((e,), t * k / e), probsum=torch.full((e,), t / e), entropy=torch.tensor(0.0),
                      tokens=t, grad=True)
    assert float(load_balance_loss([rec], e, k)) == pytest.approx(1.0)
    rec.grad = False  # 勾配を計算しない反復の記録は数えない
    assert load_balance_loss([rec], e, k) is None


@pytest.fixture
def zero_state(monkeypatch):
    monkeypatch.setattr(recurrent_module, "initial_state",
                        lambda shape, spec, device=None, dtype=None, generator=None: torch.zeros(shape, dtype=dtype))


@pytest.mark.parametrize("preset", ["R18", "MR18"])
def test_variable_iterations_equal_per_image(zero_state, preset):
    torch.manual_seed(0)
    m = build_vit({"preset": preset}).double().eval()
    x = torch.randn(5, 3, 96, 96, dtype=torch.float64)
    iters = torch.tensor([1, 3, 2, 3, 4])
    with torch.no_grad():
        a = m(x, iters=iters)["cls"]
        b = torch.cat([m(x[i:i + 1], iters=int(iters[i]))["cls"] for i in range(5)])
    assert torch.allclose(a, b, atol=1e-10, rtol=0)


def test_truncated_backprop_last_two_iterations():
    m = build_vit({"preset": "R18"})
    rec = m.spec.recurrent
    seen = []
    m.blocks[rec.prelude].register_forward_hook(lambda mod, inp, out: seen.append(torch.is_grad_enabled()))
    m(torch.randn(2, 3, 96, 96), iters=4)["cls"].sum().backward()
    assert seen == [False, False, True, True]
    assert m.adapter.weight.grad is not None and m.blocks[0].attn.qkv.weight.grad is not None


def test_checkpointing_gives_same_gradients():
    torch.manual_seed(0)
    a = build_vit({"preset": "M12", "depth": 4, "moe_blocks": [1, 3]})
    b = build_vit({"preset": "M12", "depth": 4, "moe_blocks": [1, 3]})
    b.load_state_dict(a.state_dict())
    b.set_checkpointing(True)
    x = torch.randn(2, 3, 96, 96)
    for m in (a, b):
        m(x)["cls"].pow(2).sum().backward()
    for (n, p), q in zip(a.named_parameters(), b.parameters()):
        if p.grad is None:  # 隠し用のトークンなど，使わなかったパラメータ
            assert q.grad is None, n
            continue
        assert torch.allclose(p.grad, q.grad, atol=1e-6), n


def test_flops_match_appendix_formula():
    """行列の積と畳み込みの FLOPs が付録 B の式（注意の重みの計算と重み付きの和を除く）と一致する．"""
    from torch.utils.flop_counter import FlopCounterMode

    m = build_vit(PRESETS["D12"]).eval()
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        m(torch.randn(1, 3, 224, 224))
    counts = fc.get_flop_counts()["Global"]
    mm = sum(v for k, v in counts.items() if str(k).split(".")[1] in ("mm", "addmm", "bmm", "convolution"))
    d, n = 384, 201
    expected = 2 * (196 * 768 * d + 12 * n * 12 * d * d)
    assert mm == expected


# 変更前の state_dict のキーの数と，キーを改行でつないだものの md5 の先頭 12 文字
STATE_KEYS = {"D12": (176, "6a574ffe2721"), "M12": (182, "202df93a2bf0"), "R18": (179, "148432ec86e4"),
              "D18": (260, "c314e33f404b"), "B12": (176, "6a574ffe2721"), "MR18": (185, "d17787f918fb"),
              "M12-all": (187, "a11e106e2bc8")}


@pytest.mark.parametrize("name", list(STATE_KEYS))
def test_default_state_dict_keys(name):
    import hashlib

    keys = list(build_vit(PRESETS[name]).state_dict())
    assert (len(keys), hashlib.md5("\n".join(keys).encode()).hexdigest()[:12]) == STATE_KEYS[name]


def _small(**kw):
    """2 ブロック目と 4 ブロック目が MoE の 4 ブロックの ViT（double）．"""
    cfg = {"preset": "M12", "depth": 4, "moe_blocks": [1, 3],
           "moe": {"n_experts": 6, "top_k": 2, "expert_hidden": 16, "shared_hidden": 16}}
    moe = kw.pop("moe", {})
    cfg["moe"].update(moe)
    cfg.update(kw)
    return build_vit(cfg).double().eval()


@pytest.mark.parametrize("count", ["all", "no_masked", "patches"])
def test_count_modes_use_only_counted_tokens(count):
    torch.manual_seed(0)
    m = _small(moe={"count": count})
    b, n, lead, k = 3, 36, 1 + m.spec.registers, 2
    x = torch.randn(b, 3, 96, 96, dtype=torch.float64)
    mask = torch.rand(b, n) < 0.4
    seen = {}
    for i, mm in m.moe_layers():
        mm.register_forward_hook(lambda mod, inp, out, i=i: seen.__setitem__(i, inp[0]))
    m.set_route_recording(True, keep_topi=True)
    m(x, mask=mask)
    want = {"all": torch.ones(b, lead + n, dtype=torch.bool),
            "no_masked": torch.cat([torch.ones(b, lead, dtype=torch.bool), ~mask], 1),
            "patches": torch.cat([torch.zeros(b, lead, dtype=torch.bool), ~mask], 1)}[count]
    for i, mm in m.moe_layers():
        assert mm.count_mask is None  # forward の後に戻す
        rec = mm.records[0]
        sel = want.reshape(-1)
        topi = rec.topi.reshape(-1, k)
        counts = torch.zeros(6).index_add_(0, topi[sel].reshape(-1), torch.ones(int(sel.sum()) * k))
        assert torch.equal(rec.counts, counts) and int(rec.tokens) == int(sel.sum())
        assert int(rec.counts_all.sum()) == b * (lead + n) * k
        probs = mm._scores(seen[i].reshape(-1, seen[i].shape[-1]))[0][sel]
        ref = (counts * 6 / (k * sel.sum()) * probs.mean(0)).sum()
        assert torch.allclose(load_balance_loss(mm.records, 6, k), ref, atol=1e-12)


def test_count_patches_with_variable_iterations():
    """画像ごとに反復回数が違うとき，共有ブロックの記録はその反復に入った画像の見えるパッチだけを数える．"""
    torch.manual_seed(0)
    m = build_vit({"preset": "MR18", "moe": {"count": "patches"}}).eval()
    iters = torch.tensor([1, 3, 2])
    mask = torch.rand(3, 36) < 0.4
    m.set_route_recording(True)
    with torch.no_grad():
        m(torch.randn(3, 3, 96, 96), mask=mask, iters=iters)
    vis = (~mask).sum(1)
    k = m.spec.moe.top_k
    for _, mm in m.moe_layers():
        for rec in mm.records:
            rows = rec.rows if rec.rows is not None else torch.arange(3)
            assert int(rec.tokens) == int(vis[rows].sum()) and int(rec.counts.sum()) == k * int(rec.tokens)


def test_recurrent_iteration_numbers_and_rows_are_reset():
    """共有ブロックの MoE の記録は反復の番号（1 から）を持ち，前段と後段は 0．画像ごとに回数が違うときは，その反復に入った
    画像の行を持つ．forward の後は反復の番号を 0，行を None に戻す．"""
    torch.manual_seed(0)
    m = build_vit({"preset": "MR18", "width": 64, "heads": 2, "moe": {"expert_hidden": 64, "shared_hidden": 64}}).eval()
    rec = m.spec.recurrent
    core = range(rec.prelude, rec.prelude + rec.core)
    x = torch.randn(3, 3, 64, 64)
    for iters in (3, torch.tensor([1, 3, 2])):
        m.set_route_recording(True)
        with torch.no_grad():
            m(x, iters=iters)
        for i, mm in m.moe_layers():
            its = [r.iteration for r in mm.records]
            if i in core:
                if isinstance(iters, int):
                    assert its == [1, 2, 3] and all(r.rows is None for r in mm.records)
                else:  # 反復 i に入った画像（回数の多い順に並べた先頭）
                    assert its == [1, 2, 3]
                    assert [sorted(r.rows.tolist()) for r in mm.records] == [[0, 1, 2], [1, 2], [1]]
            else:
                assert its == [0] and mm.records[0].rows is None
            assert mm.iteration == 0 and mm.rows is None
        m.set_route_recording(False)


def test_keep_all_patches_equals_plain_forward():
    torch.manual_seed(0)
    m = _small()
    x = torch.randn(2, 3, 96, 96, dtype=torch.float64)
    with torch.no_grad():
        a = m(x)
        b = m(x, keep=torch.arange(36).expand(2, -1))
        perm = torch.stack([torch.randperm(36) for _ in range(2)])
        c = m(x, keep=perm)
    for key in ("cls", "cls_token", "reg", "patch"):
        assert torch.allclose(a[key], b[key], atol=1e-12, rtol=0), key
    # 並べ替えても CLS は変わらず，パッチは並べ替わるだけ
    assert torch.allclose(c["cls"], a["cls"], atol=1e-10, rtol=0)
    assert torch.allclose(c["patch"], a["patch"].gather(1, perm.unsqueeze(-1).expand(-1, -1, 384)), atol=1e-10, rtol=0)


def test_keep_subset_matches_reference():
    torch.manual_seed(0)
    m = _small()
    b, kk, r = 3, 10, m.spec.registers
    x = torch.randn(b, 3, 96, 96, dtype=torch.float64)
    keep = torch.stack([torch.randperm(36)[:kk] for _ in range(b)])
    m.set_route_recording(True)
    with torch.no_grad():
        out = m(x, keep=keep, layers=[1, 3])
        p = m.patch_embed(x).flatten(2).transpose(1, 2) + m._pos_patches(6, 6)
        p = torch.stack([p[i, keep[i]] for i in range(b)])
        t = torch.cat([(m.cls_token + m.pos_embed[:, :1]).expand(b, -1, -1), m.register_tokens.expand(b, -1, -1), p], 1)
        mid = []
        for blk in m.blocks:
            t = blk(t)
            mid.append(t)
        y = m.norm(t)
    assert out["patch"].shape == (b, kk, 384)
    assert torch.allclose(out["cls"], y[:, 0], atol=1e-12, rtol=0)
    assert torch.allclose(out["patch"], y[:, 1 + r:], atol=1e-12, rtol=0)
    assert [o.shape for o in out["layers"]] == [(b, 1 + r + kk, 384)] * 2
    assert torch.allclose(out["layers"][0], mid[1], atol=1e-12) and torch.allclose(out["layers"][1], mid[3], atol=1e-12)
    for _, mm in m.moe_layers():
        assert mm.records[0].tokens == b * (1 + r + kk)
    with pytest.raises(ValueError):
        m(x, mask=torch.zeros(b, 36, dtype=torch.bool), keep=keep)


@pytest.mark.parametrize("count,want", [("all", 1 + 4 + 10), ("no_masked", 1 + 4 + 10), ("patches", 10)])
def test_count_with_keep(count, want):
    torch.manual_seed(0)
    m = _small(moe={"count": count})
    m.set_route_recording(True)
    with torch.no_grad():
        m(torch.randn(2, 3, 96, 96, dtype=torch.float64), keep=torch.stack([torch.randperm(36)[:10] for _ in range(2)]))
    for _, mm in m.moe_layers():
        assert int(mm.records[0].tokens) == 2 * want


def test_layers_output():
    torch.manual_seed(0)
    m = _small()
    x = torch.randn(2, 3, 96, 96, dtype=torch.float64)
    with torch.no_grad():
        out = m(x, layers=[3, 0, 2])
        plain = m(x)
    assert len(out["layers"]) == 3 and all(o.shape == (2, 1 + 4 + 36, 384) for o in out["layers"])
    assert torch.allclose(m.norm(out["layers"][0])[:, 5:], out["patch"], atol=1e-12)
    assert torch.allclose(out["cls"], plain["cls"], atol=0, rtol=0) and "layers" not in plain
    with pytest.raises(ValueError):
        m(x, layers=[4])
    with pytest.raises(NotImplementedError):
        build_vit({"preset": "R18"})(torch.randn(1, 3, 96, 96), layers=[0])


def test_readout_mean():
    torch.manual_seed(0)
    a = _small()
    b = _small(readout="mean")
    b.load_state_dict(a.state_dict())  # readout はパラメータを変えない
    x = torch.randn(2, 3, 96, 96, dtype=torch.float64)
    with torch.no_grad():
        oa, ob = a(x), b(x)
    assert torch.equal(oa["cls"], oa["cls_token"])
    assert torch.allclose(ob["cls"], ob["patch"].mean(1), atol=0, rtol=0)
    assert torch.equal(ob["cls_token"], oa["cls"])
    with pytest.raises(ValueError):
        _small(readout="max")
