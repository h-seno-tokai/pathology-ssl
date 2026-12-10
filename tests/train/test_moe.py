"""MoE の FFN の設定: 重みの正規化と倍率，cosine の router，補助の損失を使わない均し方（bias）とその更新．"""

import math

import pytest
import torch
import torch.nn.functional as F

from pathssl.backbone import MoEFFN, MoESpec, build_vit

SMALL = dict(n_experts=5, top_k=2, expert_hidden=8, shared_hidden=8)


def _probs(moe: MoEFFN, xf: torch.Tensor) -> torch.Tensor:
    """router の得点を式のとおりに書いたもの．"""
    if moe.spec.router == "linear":
        return moe.router(xf).softmax(-1)
    z = F.normalize(xf @ moe.router_proj.weight.t(), dim=-1)
    emb = F.normalize(moe.router_emb, dim=-1)
    return (z @ emb.t() / moe.router_logtemp.exp().clamp_min(0.05)).softmax(-1)


def _reference(moe: MoEFFN, x: torch.Tensor) -> torch.Tensor:
    """トークンごとに，選び方（s + b の上位 k 個）と重み（s から作る）を式のとおりに書いた参照．"""
    sp = moe.spec
    xf = x.reshape(-1, x.shape[-1])
    probs = _probs(moe, xf)
    ref = moe.shared_fc2(F.gelu(moe.shared_fc1(xf)))
    for t in range(xf.shape[0]):
        sel = probs[t] + moe.bias if sp.balance == "bias" else probs[t]
        i = sel.topk(sp.top_k).indices
        g = probs[t][i]
        if sp.gate_norm == "topk":
            g = g / g.sum()
        for w, e in zip(g * sp.route_scale, i):
            ref[t] = ref[t] + w * (F.gelu(xf[t] @ moe.w1[e]) @ moe.w2[e])
    return ref.view_as(x)


@pytest.mark.parametrize("kw", [dict(gate_norm="topk"), dict(gate_norm="topk", route_scale=0.7),
                                dict(route_scale=2.0), dict(router="cosine", router_dim=4),
                                dict(router="cosine", gate_norm="topk", balance="bias")])
def test_options_match_per_token_reference(kw):
    torch.manual_seed(0)
    moe = MoEFFN(16, MoESpec(**SMALL, **kw)).double()
    if moe.spec.balance == "bias":
        moe.bias.copy_(torch.tensor([0.0, 0.3, -0.2, 0.0, 0.1]))
    x = torch.randn(3, 7, 16, dtype=torch.float64)
    assert torch.allclose(moe(x), _reference(moe, x), atol=1e-12, rtol=0)


@pytest.mark.parametrize("gate_norm", ["none", "topk"])
def test_gate_sum(gate_norm):
    """エキスパートをすべて同じにすると，出力は（重みの和）×（エキスパートの出力）．topk では和が route_scale になる．"""
    torch.manual_seed(0)
    moe = MoEFFN(16, MoESpec(**SMALL, gate_norm=gate_norm, route_scale=0.6)).double()
    with torch.no_grad():
        moe.shared_fc2.weight.zero_()
        moe.w1.copy_(moe.w1[:1].expand_as(moe.w1))
        moe.w2.copy_(moe.w2[:1].expand_as(moe.w2))
    moe.records = []
    x = torch.randn(2, 6, 16, dtype=torch.float64)
    y = moe(x)
    ex = F.gelu(x @ moe.w1[0]) @ moe.w2[0]
    top = moe.router(x).softmax(-1).topk(2).values.sum(-1, keepdim=True).detach()  # 正規化する前の s の和
    want = 0.6 * ex if gate_norm == "topk" else 0.6 * top * ex
    assert torch.allclose(y, want, atol=1e-14, rtol=0)
    rec = moe.records[0]
    assert float(rec.topsum) == pytest.approx(float(top.mean()), abs=1e-12)
    assert rec.temp is None and torch.equal(rec.counts_all, rec.counts) and rec.tokens == 12


def test_cosine_router_parameters_and_temperature():
    torch.manual_seed(0)
    spec = MoESpec(**SMALL, router="cosine", router_dim=4, router_temp=0.3)
    moe = MoEFFN(16, spec).double()
    assert not hasattr(moe, "router") or not isinstance(moe.router, torch.nn.Module)
    shapes = {n: tuple(p.shape) for n, p in moe.named_parameters() if "router" in n}
    assert shapes == {"router_proj.weight": (4, 16), "router_emb": (5, 4), "router_logtemp": ()}
    assert torch.allclose(moe.router_emb.norm(dim=-1), torch.full((5,), 0.1, dtype=torch.float64))
    assert float(moe.router_temp().detach()) == pytest.approx(0.3)
    moe.records = []
    x = torch.randn(2, 5, 16, dtype=torch.float64)
    moe(x).sum().backward()
    assert moe.router_logtemp.grad is not None and moe.router_emb.grad is not None
    assert float(moe.records[0].temp) == pytest.approx(0.3)
    with torch.no_grad():
        moe.router_logtemp.fill_(math.log(0.01))
    assert float(moe.router_temp().detach()) == pytest.approx(0.05)  # 下限で切る
    assert torch.allclose(moe(x), _reference(moe, x), atol=1e-12, rtol=0)
    with pytest.raises(ValueError):
        MoESpec(router="cosine", router_temp=0.01)
    # ViT に入れたときも，router のパラメータの名前は ".ffn.router" で拾える
    vit = build_vit({"preset": "M12", "depth": 2, "moe_blocks": [1], "moe": {"router": "cosine"}})
    names = {n for n, _ in vit.named_parameters() if ".ffn.router" in n}
    assert names == {"blocks.1.ffn.router_proj.weight", "blocks.1.ffn.router_emb", "blocks.1.ffn.router_logtemp"}


def test_bias_changes_only_the_selection():
    """bias の大きいエキスパートは必ず選ばれ，小さいものは選ばれない．重みは bias のない得点から作る．"""
    torch.manual_seed(0)
    moe = MoEFFN(16, MoESpec(**SMALL, balance="bias")).double()
    assert "bias" in dict(moe.named_buffers()) and "bias" not in dict(moe.named_parameters())
    assert "bias" not in MoEFFN(16, MoESpec(**SMALL)).state_dict()
    moe.bias.copy_(torch.tensor([0.0, 0.0, 1.0, 0.0, -1.0]))
    moe.records, moe.keep_topi = [], True
    x = torch.randn(3, 7, 16, dtype=torch.float64)
    y = moe(x)
    rec = moe.records[0]
    assert rec.counts[2] == 21 and rec.counts[4] == 0
    assert torch.allclose(y, _reference(moe, x), atol=1e-12, rtol=0)
    probs = moe.router(x.reshape(-1, 16)).softmax(-1)
    picked = probs.gather(-1, rec.topi.reshape(-1, 2)).detach()
    assert float(rec.topsum) == pytest.approx(float(picked.sum(-1).mean()), abs=1e-12)


def _bias_moe(**kw) -> MoEFFN:
    return MoEFFN(8, MoESpec(n_experts=4, top_k=1, expert_hidden=4, shared_hidden=4, balance="bias", **kw))


def test_update_bias_error_mean_zero_and_clip():
    moe = _bias_moe(bias_rate=0.1, bias_clip=0.3)
    moe.update_bias(torch.tensor([10, 20, 30, 20]))  # c̄ = 20，ε = (10, 0, −10, 0)
    want = torch.tensor([0.05, 0.0, -0.05, 0.0])
    assert torch.allclose(moe.bias, want, atol=1e-6) and abs(float(moe.bias.mean())) < 1e-7
    moe.update_bias(torch.tensor([0, 20, 20, 40]))  # ε = (20, 0, 0, −20) → (0.15, 0, −0.05, −0.1) の平均を引く
    want = torch.tensor([0.15, 0.0, -0.05, -0.1])
    assert torch.allclose(moe.bias, want - want.mean(), atol=1e-6) and abs(float(moe.bias.mean())) < 1e-7
    big = _bias_moe(bias_rate=1.0, bias_clip=0.3)
    big.update_bias(torch.tensor([0, 10, 30, 40]))  # 増分 (1, 0.5, −0.5, −1) を ±0.3 で切る
    assert torch.allclose(big.bias, torch.tensor([0.3, 0.3, -0.3, -0.3]))


def test_update_bias_sign_has_no_centering_or_clip():
    moe = _bias_moe(bias_rate=0.1, bias_update="sign", bias_clip=0.3)
    for _ in range(5):
        moe.update_bias(torch.tensor([10, 10, 10, 50]))  # c̄ = 20，sign(ε) = (1, 1, 1, −1)
    assert torch.allclose(moe.bias, torch.tensor([0.5, 0.5, 0.5, -0.5]), atol=1e-6)


@pytest.mark.parametrize("update", ["error", "sign"])
def test_update_bias_tolerance(update):
    moe = _bias_moe(bias_rate=0.1, bias_update=update, bias_tolerance=0.2)
    moe.update_bias(torch.tensor([18.0, 22.0, 30.0, 10.0]))  # c / c̄ = (0.9, 1.1, 1.5, 0.5)．前の 2 つは許容の中
    want = [0.0, 0.0, -0.05, 0.05] if update == "error" else [0.0, 0.0, -0.1, 0.1]
    assert torch.allclose(moe.bias, torch.tensor(want), atol=1e-6)


def test_update_bias_errors():
    with pytest.raises(RuntimeError):
        MoEFFN(8, MoESpec(n_experts=4, top_k=1, expert_hidden=4, shared_hidden=4)).update_bias(torch.ones(4))
    with pytest.raises(ValueError):
        _bias_moe().update_bias(torch.ones(5))
    with pytest.raises(ValueError):
        MoESpec(balance="none")
