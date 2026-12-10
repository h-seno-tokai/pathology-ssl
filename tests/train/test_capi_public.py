"""CAPI の公開コード（facebookresearch/capi の ``model.py`` と ``utils.py``）との数値の照合（CPU・float32）．

公開コードはリポジトリに写さない．環境変数 ``PATHSSL_CAPI_PUBLIC`` にその 2 つのファイルのあるディレクトリを与えたときだけ
実行し，なければ飛ばす．公開コードの依存（jaxtyping，omegaconf）は型の注釈にだけ使われるので，この試験の間だけ空の
代わりを置く．``utils.py`` からは ``WeightNorm`` と ``weight_norm`` の定義だけを読む．

1. encoder（RoPE の backbone），predictor の logit，teacher のパッチ，評価の pool: 公開コードの重みを写して同じ入力を通すと，
   RoPE の角度の並べ（公開コードは [行 f, 行 f, 列 f, 列 f]，このリポジトリは [行 f, 列 f, 行 f, 列 f]）を揃えた公開コードと
   一致する（drop_path 0 と 0.2）．並べを揃えなければ一致しない（意図した直し）．
2. クラスタリング: 位置ごとの Sinkhorn-Knopp の割り当て，重心の損失，C と b の勾配が公開コードの ``OnlineClustering`` と一致する．
   student の予測の損失は公開コードの式と一致する．
3. 予定: warmup の後の学習率と，teacher の係数（1 − 学習率）が公開コードの ``WarmupThenCosine`` と一致する．
   warmup の中は違う（公開コードは ``linspace(始め, 最大, warmup)`` で warmup − 1 回目に最大に達し，このリポジトリは
   step / warmup）．その今の違いをそのまま確かめる．公開コードの式を選ぶ ``optim.schedule: capi``（``CapiSchedules``）は，
   学習率と EMA の係数（momentum_schedule の形と 1 − 学習率）が warmup の中も総数の後も Python の float でビット単位で同じ．
4. param group: 公開コードの ``get_params_groups``（``utils.py``）で決まる名前ごとの lr と weight decay の倍率が，
   このリポジトリの ``optimizer_groups``（``wd_rule: capi``）の倍率と一致する．クラスタリングの別の AdamW の lr
   （本体の半分）と weight decay（AdamW の既定 0.01 ＝ 本体 0.1 の 0.1 倍）も．
5. 隠し方（``data.py`` の定義だけを読む）: 逆ブロックの見せる数は同じで，形の分布は違う（公開コードは h = ceil√(Na)，
   w = ceil√(N/a)，このリポジトリは h = round√(Na)，w = ceil(N/h)）．その今の違い（全変動距離）をそのまま確かめる．
   予測する数の式 ``int``（``pathssl.masking.select``）は公開コードの ``collate_data_and_cast`` と同じ数になり，学習の既定は
   今の式 ``ceil`` のまま．
   公開コードの形の逆ブロック ``inverse_capi``（``pathssl.masking.blocks.inverse_block_masks_capi``）は，公開コードの
   ``InverseBlockMasking`` に同じ乱数の列（``random.uniform`` と ``random.randint`` を numpy の Generator の同じ引き方にした
   もの）を与えると，見せる位置が 1 枚ずつ同じ．
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from pathssl.backbone import CAPI_LAYOUT

ENV = "PATHSSL_CAPI_PUBLIC"
PUBLIC = Path(os.environ[ENV]) if os.environ.get(ENV) else None


@pytest.fixture(scope="module", autouse=True)
def _public_code(request):
    """公開コードが無ければ飛ばす（``--require-capi-public`` なら失敗にする）．"""
    if PUBLIC is None or not (PUBLIC / "model.py").is_file() or not (PUBLIC / "utils.py").is_file():
        msg = f"CAPI の公開コードがない（{ENV} で model.py と utils.py の場所を与える）"
        if request.config.getoption("--require-capi-public"):
            pytest.fail(msg)
        pytest.skip(msg)


def _public_utils(start: str, end: str, ns: dict) -> dict:
    """公開コードの ``utils.py`` の ``start`` から ``end`` の前までの定義だけを読む．"""
    src = (PUBLIC / "utils.py").read_text(encoding="utf-8")
    exec(src[src.index(start):src.index(end)], ns)  # noqa: S102
    return ns


def _shim_modules() -> dict[str, types.ModuleType]:
    class _Sub:
        def __getitem__(self, item):
            return object

    jt = types.ModuleType("jaxtyping")
    jt.Float = jt.Int = jt.Bool = _Sub()
    oc = types.ModuleType("omegaconf")
    oc.OmegaConf = type("OmegaConf", (), {})
    src = (PUBLIC / "utils.py").read_text(encoding="utf-8")
    ut = types.ModuleType("utils")
    from typing import Any

    from torch import norm_except_dim
    from torch.nn import Module
    from torch.nn.parameter import Parameter, UninitializedParameter

    ut.__dict__.update(Any=Any, Module=Module, Parameter=Parameter, UninitializedParameter=UninitializedParameter,
                       norm_except_dim=norm_except_dim, torch=torch, nn=nn)
    exec(src[src.index("class WeightNorm"):src.index("def _get_available_port")], ut.__dict__)  # noqa: S102
    return {"jaxtyping": jt, "omegaconf": oc, "utils": ut}


@pytest.fixture(scope="module")
def pub(_public_code):
    saved = {k: sys.modules.get(k) for k in ("jaxtyping", "omegaconf", "utils")}
    sys.modules.update(_shim_modules())
    try:
        spec = importlib.util.spec_from_file_location("capi_public_model", PUBLIC / "model.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# ---------------------------------------------------------------------------- 1. encoder と predictor

D, H, DEPTH, P, IMG, R = 64, 2, 2, 16, 96, 16
G = IMG // P


def _pair(pub, dp: float):
    from pathssl.backbone import ViTSpec, build_vit
    from pathssl.ssl import capi_predictor

    torch.manual_seed(0)
    pm = pub.EncoderDecoder(patch_size=P, n_registers=R, transformers_kwargs=dict(
        embed_dim=D, drop_path_rate=dp, block_kwargs=dict(attn_kwargs=dict(num_heads=H))),
        encoder_kwargs=dict(depth=DEPTH), decoder_kwargs=dict(depth=DEPTH // 2)).init_weights()
    phead = pub.L2NormLinear(D, 32)
    spec = ViTSpec(width=D, depth=DEPTH, heads=H, patch=P, img_size=IMG, registers=R, **CAPI_LAYOUT, readout="mean",
                   drop_path=dp, pos="rope2d", rope_max_freq=7.0, rope_min_freq=7e-4, rope_register_coords="edge",
                   rope_scale_reg_to_visible=True)
    vit = build_vit(spec)
    j = {"pred_dim": D, "pred_depth": DEPTH // 2, "pred_heads": H, "n_clusters": 32, "pred_pos": "rope2d"}
    pred = capi_predictor(D, G, j, capi=True, spec=spec, drop_path=dp)
    with torch.no_grad():
        vit.patch_embed.weight.copy_(pm.patch_embed.weight)
        vit.patch_embed.bias.copy_(pm.patch_embed.bias)
        vit.register_tokens.copy_(pm.registers)
        for b, pb in zip(vit.blocks, pm.encoder.blocks):
            a = pb.residual1.fn
            b.norm1.weight.copy_(pb.residual1.norm.weight)
            b.norm2.weight.copy_(pb.residual2.norm.weight)
            b.attn.qkv.weight.copy_(torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]))
            b.attn.proj.weight.copy_(a.proj.weight)
            b.ffn.fc1.weight.copy_(pb.residual2.fn.fc1.weight)
            b.ffn.fc2.weight.copy_(pb.residual2.fn.fc2.weight)
        for b, pb in zip(pred.blocks, pm.decoder.blocks):
            a = pb.residual1.fn
            b.norm_q.weight.copy_(pb.residual1.norm.weight)
            b.norm2.weight.copy_(pb.residual2.norm.weight)
            b.attn.q.weight.copy_(a.q_proj.weight)
            b.attn.kv.weight.copy_(torch.cat([a.k_proj.weight, a.v_proj.weight]))
            b.attn.proj.weight.copy_(a.proj.weight)
            b.mlp.fc1.weight.copy_(pb.residual2.fn.fc1.weight)
            b.mlp.fc2.weight.copy_(pb.residual2.fn.fc2.weight)
        pred.mask_token.copy_(pm.mask_token.view(1, 1, D))
        pred.head.last_layer.weight_v.copy_(phead.last_layer.weight_v)
        pred.head.last_layer.weight_g.copy_(phead.last_layer.weight_g)
    return pm, phead, vit, pred


def _inputs():
    from pathssl.ssl.masking import inverse_block_masks

    b, k = 5, 3
    x = torch.randn(b, 3, IMG, IMG, generator=torch.Generator().manual_seed(1))
    vis, hid = inverse_block_masks(np.random.default_rng(0), b, grid=G, mask_ratio=0.65)
    vis, hid = torch.from_numpy(vis), torch.from_numpy(hid)
    return x, vis, hid[:, :k]


def _run_repo(vit, pred, x, vis, query, train: bool):
    from pathssl.nn.pos.rope2d import grid_coords

    for m in (vit, pred):
        m.train(train)
    b, k = query.shape
    g = grid_coords(G, G)
    torch.manual_seed(123)
    with torch.set_grad_enabled(train):
        o = vit(x, keep=vis)
        logits = pred(o["patch"], query, prefix=o["prefix"], q_coords=g[query], k_coords=o["coords"])
    with torch.no_grad():
        for m in (vit, pred):
            m.eval()
        t = vit(x)
        pool = pred.pool(t["prefix"], t["patch"], q_coords=g.unsqueeze(0), k_coords=t["coords"])
    return o["patch"].detach(), logits.detach().reshape(b * k, -1), t["patch"], pool


def _run_public(pm, phead, x, vis, query, train: bool):
    b, k = query.shape
    n = G * G
    vis_abs = (vis + torch.arange(b)[:, None] * n).flatten()
    pred_abs = (query + torch.arange(b)[:, None] * n).flatten()
    pm.train(train)
    torch.manual_seed(123)
    with torch.set_grad_enabled(train):
        enc, dec = pm.forward_pretrain(x, visible_indices=vis_abs, predict_indices=pred_abs, do_prediction=True)
        logits = phead(dec)
    pm.eval()
    with torch.no_grad():
        tenc, _ = pm.forward_pretrain(x)
        pool, _, _ = pm(x)
    return enc.detach(), logits.detach(), tenc, pool


def _relayout_public_rope(pub, pm, vit):
    """公開コードの周波数の表を，このリポジトリの角度の並べ [行 f, 列 f, 行 f, 列 f] にする．"""
    hd = D // H
    q4 = hd // 4
    f = vit.rope_freqs
    fl = torch.zeros(2, hd)
    fl[0, 0:q4], fl[1, q4:2 * q4], fl[0, 2 * q4:3 * q4], fl[1, 3 * q4:] = f, f, f, f
    for mod in pm.modules():
        if isinstance(mod, pub.Rope):
            mod.freqs.data.copy_(fl)


@pytest.mark.parametrize("dp", [0.0, 0.2])
def test_encoder_predictor_teacher_and_pool_match_public(pub, dp):
    pm, phead, vit, pred = _pair(pub, dp)
    f_pub = pm.encoder.blocks[0].residual1.fn.rope.freqs.data
    assert torch.equal(f_pub[0, : D // H // 4], vit.rope_freqs)  # 周波数の値は同じ
    x, vis, query = _inputs()
    train = dp > 0
    mine = _run_repo(vit, pred, x, vis, query, train)
    as_is = _run_public(pm, phead, x, vis, query, train)
    assert not torch.allclose(mine[0], as_is[0], atol=1e-2)  # 角度の並べは意図して直している
    _relayout_public_rope(pub, pm, vit)
    ref = _run_public(pm, phead, x, vis, query, train)
    for name, a, b in zip(("encoder", "logits", "teacher", "pool"), mine, ref):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6, msg=name)


# ---------------------------------------------------------------------------- 2. クラスタリング


def test_positionwise_clustering_matches_public(pub):
    from pathssl.ssl import OnlineClustering, position_groups

    torch.manual_seed(0)
    b, n, d, k = 64, 16, 32, 128
    tok = torch.randn(b, n, d) + 0.5 * torch.randn(1, n, d)
    po = pub.OnlineClustering(d, k, bias=True, n_sk_iter=3, target_temp=0.06, pred_temp=0.12)
    with torch.no_grad():
        po.layer.bias.copy_(0.1 * torch.randn(k))
    a_pub, loss_pub = po(tok.transpose(0, 1))  # 公開コードは (位置, 画像, D) で位置ごとに均す
    loss_pub.backward()
    a_pub = a_pub.transpose(0, 1)
    ro = OnlineClustering(d, k, 0.06, 0.12, 3)
    with torch.no_grad():
        ro.centroids.copy_(po.layer.weight)
        ro.bias.copy_(po.layer.bias)
    query = torch.stack([torch.randperm(n)[:4] for _ in range(b)])
    res = ro.assign_grouped(tok, position_groups(n, n), query)
    want = torch.stack([a_pub[i, query[i]] for i in range(b)])
    torch.testing.assert_close(res["targets"].float(), want, rtol=0, atol=1e-4)
    torch.testing.assert_close(res["loss"], loss_pub.detach(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(ro.centroids.grad, po.layer.weight.grad, rtol=1e-4, atol=1e-7)
    torch.testing.assert_close(ro.bias.grad, po.layer.bias.grad, rtol=1e-4, atol=1e-7)


def test_student_prediction_loss_matches_public_formula():
    from pathssl.ssl.jepa import cluster_prediction_loss

    torch.manual_seed(0)
    b, q, k = 16, 4, 64
    logits = torch.randn(b, q, k)
    tgt = torch.softmax(torch.randn(b, q, k) * 3, -1)
    want = -torch.sum(tgt.reshape(-1, k) * F.log_softmax(logits.reshape(-1, k) / 0.12, -1), -1).mean()
    torch.testing.assert_close(cluster_prediction_loss(logits, tgt, 0.12).mean(), want, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------- 3. 予定


def _public_schedules(total: int, warm: int):
    w = _public_utils("class WarmupThenCosine", "def send_data", {"np": np})["WarmupThenCosine"]
    lr = w(base_value=2e-3, final_value=0, total_iters=total, warmup_iters=warm, truncate_cos=0.8)
    mom = w(base_value=0.998, final_value=1.0, start_warmup_value=1.0, total_iters=total, warmup_iters=warm,
            truncate_cos=0.8)
    return lr, mom


def _repo_schedules(total: int, warm: int):
    from pathssl.train.trainer import Schedules

    return Schedules(total=total, lr=2e-3, min_lr=0.0, warmup=warm, wd=(0.1, 0.1), ema=(0, 0), temp=(0, 0),
                     temp_warmup=0, freeze_last=0, ema_shape="lr", lr_truncate=0.8)


def test_schedule_matches_public_after_warmup():
    total, warm = 1000, 100
    lr_p, mom_p = _public_schedules(total, warm)
    r = _repo_schedules(total, warm)
    assert max(abs(lr_p[i] - r.at(i)["lr"]) for i in range(warm, total)) < 1e-12
    assert max(abs(mom_p[i] - r.at(i)["ema"]) for i in range(warm, total)) < 1e-12


def test_schedule_during_warmup_differs_from_public_by_one_step():
    """warmup の中: 公開コードは i / (warmup − 1)，このリポジトリは i / warmup（今の違いをそのまま確かめる）．"""
    total, warm = 1000, 100
    lr_p, mom_p = _public_schedules(total, warm)
    r = _repo_schedules(total, warm)
    for i in range(warm):
        assert lr_p[i] == pytest.approx(2e-3 * i / (warm - 1), rel=1e-12, abs=1e-18)
        assert r.at(i)["lr"] == pytest.approx(2e-3 * i / warm, rel=1e-12, abs=1e-18)
        assert mom_p[i] == pytest.approx(1 - lr_p[i], rel=0, abs=1e-12)  # 公開コードの EMA も 1 − 学習率
        assert r.at(i)["ema"] == pytest.approx(1 - r.at(i)["lr"], rel=0, abs=1e-15)
    assert lr_p[0] == r.at(0)["lr"] == 0.0 and lr_p[warm - 1] == 2e-3 and r.at(warm - 1)["lr"] < 2e-3


@pytest.mark.parametrize("total, warm, trunc, lr, min_lr, start", [
    (1000, 100, 0.8, 2e-3, 0.0, 0.0), (777, 50, 1.0, 1e-3, 1e-6, 0.1), (500, 0, 0.8, 5e-4, 0.0, 0.0),
    (300, 299, 0.5, 3e-4, 1e-5, 0.0)])
@pytest.mark.parametrize("ema_shape", ["cosine", "lr"])
def test_capi_schedule_is_the_public_schedule_bitwise(total, warm, trunc, lr, min_lr, start, ema_shape):
    """``optim.schedule: capi``（``CapiSchedules``）: 学習率と EMA の係数が公開コードの ``WarmupThenCosine`` と Python の float で
    ビット単位で同じ（warmup の中，その後，総数の後）．EMA は ema_shape が cosine なら公開コードの momentum_schedule の形，
    lr なら 1 − 学習率．"""
    from pathssl.train.engine import CapiSchedules

    w = _public_utils("class WarmupThenCosine", "def send_data", {"np": np})["WarmupThenCosine"]
    lr_p = w(base_value=lr, final_value=min_lr, total_iters=total, warmup_iters=warm, start_warmup_value=start * lr,
             truncate_cos=trunc)
    mom_p = w(base_value=0.999, final_value=1.0, start_warmup_value=1.0, total_iters=total, warmup_iters=warm,
              truncate_cos=trunc)
    r = CapiSchedules(total=total, lr=lr, min_lr=min_lr, warmup=warm, wd=(0.1, 0.1), ema=(0.999, 1.0), temp=(0, 0),
                      temp_warmup=0, freeze_last=0, warmup_start=start, ema_shape=ema_shape, lr_truncate=trunc)
    for i in range(total + 3):
        v = r.at(i)
        assert v["lr"] == float(lr_p[i]), i
        want = float(mom_p[i]) if ema_shape == "cosine" else 1.0 - float(lr_p[i])
        assert v["ema"] == want, i


# ---------------------------------------------------------------------------- 4. param group

# このリポジトリの名前 → 公開コードの名前（EncoderDecoder と L2NormLinear．融合した射影は射影ごとの名前の組）
_NAME_MAP = [
    ("backbone.register_tokens", ("registers",)),
    ("backbone.patch_embed.weight", ("patch_embed.weight",)),
    ("backbone.patch_embed.bias", ("patch_embed.bias",)),
    ("backbone.blocks.{i}.norm1.weight", ("encoder.blocks.{i}.residual1.norm.weight",)),
    ("backbone.blocks.{i}.attn.qkv.weight", ("encoder.blocks.{i}.residual1.fn.q_proj.weight",
                                            "encoder.blocks.{i}.residual1.fn.k_proj.weight",
                                            "encoder.blocks.{i}.residual1.fn.v_proj.weight")),
    ("backbone.blocks.{i}.attn.proj.weight", ("encoder.blocks.{i}.residual1.fn.proj.weight",)),
    ("backbone.blocks.{i}.norm2.weight", ("encoder.blocks.{i}.residual2.norm.weight",)),
    ("backbone.blocks.{i}.ffn.fc1.weight", ("encoder.blocks.{i}.residual2.fn.fc1.weight",)),
    ("backbone.blocks.{i}.ffn.fc2.weight", ("encoder.blocks.{i}.residual2.fn.fc2.weight",)),
    ("predictor.mask_token", ("mask_token",)),
    ("predictor.blocks.{i}.norm_q.weight", ("decoder.blocks.{i}.residual1.norm.weight",)),
    ("predictor.blocks.{i}.attn.q.weight", ("decoder.blocks.{i}.residual1.fn.q_proj.weight",)),
    ("predictor.blocks.{i}.attn.kv.weight", ("decoder.blocks.{i}.residual1.fn.k_proj.weight",
                                            "decoder.blocks.{i}.residual1.fn.v_proj.weight")),
    ("predictor.blocks.{i}.attn.proj.weight", ("decoder.blocks.{i}.residual1.fn.proj.weight",)),
    ("predictor.blocks.{i}.norm2.weight", ("decoder.blocks.{i}.residual2.norm.weight",)),
    ("predictor.blocks.{i}.mlp.fc1.weight", ("decoder.blocks.{i}.residual2.fn.fc1.weight",)),
    ("predictor.blocks.{i}.mlp.fc2.weight", ("decoder.blocks.{i}.residual2.fn.fc2.weight",)),
    ("predictor.head.last_layer.weight_v", ("head.last_layer.weight_v",)),
    ("predictor.head.last_layer.weight_g", ("head.last_layer.weight_g",)),
]


def _to_public(name: str) -> tuple[str, ...]:
    import re

    for mine, theirs in _NAME_MAP:
        pat = "^" + re.escape(mine).replace(r"\{i\}", r"(\d+)") + "$"
        m = re.match(pat, name)
        if m:
            return tuple(t.replace("{i}", m.group(1)) if m.groups() else t for t in theirs)
    raise KeyError(name)


def test_param_groups_match_public(pub):
    import collections
    import logging
    from typing import Any

    from pathssl.backbone import ViTSpec, build_vit
    from pathssl.ssl import OnlineClustering
    from pathssl.train.jepa import JEPANet
    from pathssl.train.trainer import optimizer_groups
    from tests.support.trainers import load_cfg

    ns = _public_utils("def remove_fsdp_compile_names", "class WarmupThenCosine",
                       {"defaultdict": collections.defaultdict, "Any": Any, "logger": logging.getLogger("capi_public")})
    pcfg = yaml.safe_load((PUBLIC / "default_pretrain_config.yaml").read_text(encoding="utf-8"))
    po = pcfg["optim"]
    stu = nn.ModuleDict({"backbone": pub.EncoderDecoder(patch_size=P, n_registers=R, transformers_kwargs=dict(
        embed_dim=D, drop_path_rate=0.0, block_kwargs=dict(attn_kwargs=dict(num_heads=H))),
        encoder_kwargs=dict(depth=DEPTH), decoder_kwargs=dict(depth=DEPTH // 2)).init_weights(),
        "head": pub.L2NormLinear(D, 32)})
    groups = ns["get_params_groups"](stu, patch_embed_lr_mult=po["patch_embed_lr_mult"],
                                     rope_lr_mult=po["rope_lr_mult"], layernorm_wd_mult=po["layernorm_wd_mult"])
    names = {id(p): ns["remove_fsdp_compile_names"](n) for n, p in stu.named_parameters()}
    public = {names[id(p)]: (g["lr_multiplier"], g["wd_multiplier"]) for g in groups for p in g["params"]}
    # 公開コードの rope の周波数は lr 0 の parameter，このリポジトリは学習しない buffer
    assert {n for n in public if "rope" in n} and all(public[n][0] == 0.0 for n in public if "rope" in n)

    cfg = load_cfg("ca-d-s12-227m.yaml")
    o, j = cfg["optim"], cfg["jepa"]
    spec = ViTSpec(width=D, depth=DEPTH, heads=H, patch=P, img_size=IMG, registers=R, **CAPI_LAYOUT, readout="mean",
                   pos="rope2d", rope_max_freq=7.0, rope_min_freq=7e-4, rope_register_coords="edge",
                   rope_scale_reg_to_visible=True)
    jj = {"pred_dim": D, "pred_depth": DEPTH // 2, "pred_heads": H, "n_clusters": 32, "pred_pos": "rope2d",
          "pred_pos_grad": None, "pred_pos_mem": None}
    net = JEPANet(build_vit(spec), "capi", jj)
    oc = OnlineClustering(D, 32)
    named = list(net.named_parameters()) + [(f"clustering.{n}", p) for n, p in oc.named_parameters()]
    scales = {"clustering.": float(j["centroid_lr_scale"]), "backbone.patch_embed.": float(j["patch_embed_lr_scale"])}
    gs, modes, lrs, wds = optimizer_groups(named, o, scales, {"clustering.": float(j["centroid_wd_scale"])})
    mine = {}
    by_id = {id(p): n for n, p in named}
    for g, mode, lr, wd in zip(gs, modes, lrs, wds):
        for p in g["params"]:
            mine[by_id[id(p)]] = (float(lr), 0.0 if mode == "zero" else float(wd))
    assert not any("rope" in n for n in mine)
    seen = set()
    for n, (lr, wd) in mine.items():
        if n.startswith("clustering."):
            continue
        for t in _to_public(n):
            assert public[t] == (lr, wd), (n, t, public[t], (lr, wd))
            seen.add(t)
    assert seen == {n for n in public if "rope" not in n}
    # クラスタリング: 公開コードは別の AdamW（weight decay は AdamW の既定），lr は clustering_optimizer の予定
    co = pcfg["capi"]["clustering_optimizer"]
    assert "weight_decay" not in co["kwargs"]
    adamw_default = torch.optim.AdamW([torch.zeros(1, requires_grad=True)]).defaults["weight_decay"]
    for n in ("clustering.centroids", "clustering.bias"):
        lr, wd = mine[n]
        assert lr == co["lr_schedule"]["base_value"] / po["lr_schedule"]["base_value"]
        assert wd * po["weight_decay"] == pytest.approx(adamw_default, rel=1e-12)
    assert float(o["norm_wd_scale"]) == po["layernorm_wd_mult"] and o["wd_rule"] == "capi"


# ---------------------------------------------------------------------------- 5. 隠し方と予測する数


def _public_data(*names: str) -> dict:
    """公開コードの ``data.py`` から隠し方の定義（``random_boolean_array`` から ``collate_data_and_cast`` の終わりまで）を読む．"""
    import gc
    import math
    import random
    from collections.abc import Callable

    src = (PUBLIC / "data.py").read_text(encoding="utf-8")
    start = src.index("def random_boolean_array")
    rest = src.index("def collate_data_and_cast") + 1
    ends = [i for i in (src.find("\ndef ", rest), src.find("\nclass ", rest)) if i >= 0]
    end = min(ends) if ends else len(src)
    ns = {"math": math, "random": random, "np": np, "torch": torch, "gc": gc, "Callable": Callable,
          "jt": _shim_modules()["jaxtyping"]}
    exec(src[start:end], ns)  # noqa: S102
    return ns


def _shape_counts(masks, g: int):
    """見せた位置の行と列の数（巡回シフトの前の長方形の縦と横）の度数．"""
    import collections

    c = collections.Counter()
    for m in masks:
        m = m.reshape(g, g)
        c[(int(m.any(1).sum()), int(m.any(0).sum()))] += 1
    return c


# 逆ブロックの形の分布の今の違い（公開コードは h = ceil√(Na)，w = ceil√(N/a) の長方形をラスタ順で切り，このリポジトリは
# h = round√(Na)，w = ceil(N/h)．公開コードの random の種 0，このリポジトリの numpy の種 0，5,000 回）
SHAPE_TV = {14: 0.1742, 16: 0.263}


@pytest.mark.parametrize("g", [14, 16])
def test_inverse_block_shape_differs_from_public_by_the_recorded_distance(g):
    import random

    from pathssl.masking import make_masks

    if not (PUBLIC / "data.py").is_file():
        pytest.fail("公開コードの data.py がない")
    ns = _public_data()
    n, t = g * g, 5000
    n_masked = int(n * 0.65)
    gen = ns["InverseBlockMasking"]((g, g), roll=True)
    random.seed(0)
    pub = [~gen(n_masked).reshape(-1) for _ in range(t)]
    assert all(int((~m).sum()) == n_masked for m in pub)
    got = make_masks("inverse", {"mask_ratio": 0.65}, np.random.default_rng(0), t, g)
    rep = np.zeros((t, n), dtype=bool)
    rep[np.arange(t)[:, None], got["vis"].numpy()] = True
    assert int(rep[0].sum()) == n - n_masked  # 見せる数は同じ（14 × 14 で 69，16 × 16 で 90）
    a, b = _shape_counts(pub, g), _shape_counts(rep, g)
    tv = 0.5 * sum(abs(a[k] - b[k]) / t for k in set(a) | set(b))
    assert round(tv, 4) == SHAPE_TV[g]


class _SameStream:
    """公開コードの ``random.uniform``・``random.randint``（両端を含む）を，numpy の Generator の同じ引き方で返す．"""

    def __init__(self, rng):
        self.rng = rng

    def uniform(self, a, b):
        return self.rng.uniform(a, b)

    def randint(self, a, b):
        return int(self.rng.integers(a, b + 1))


@pytest.mark.parametrize("g", [8, 14, 16])
@pytest.mark.parametrize("ratio", [0.25, 0.5, 0.65, 0.75])
@pytest.mark.parametrize("roll", [True, False])
def test_inverse_capi_is_the_public_generator_with_the_same_random_stream(g, ratio, roll):
    """``inverse_capi``（``inverse_block_masks_capi``）: 公開コードの ``InverseBlockMasking`` に同じ乱数の列を与えると，見せる
    位置が 1 枚ずつ同じ（形 h = ceil√(Nv·a)，w = ceil√(N/a) と縦横比の範囲，ラスタ順で切る，見せる数 N − int(rN)，roll）．"""
    from pathssl.masking import make_masks

    if not (PUBLIC / "data.py").is_file():
        pytest.fail("公開コードの data.py がない")
    ns = _public_data()
    n = g * g
    n_masked = int(n * ratio)
    gen = ns["InverseBlockMasking"]((g, g), roll=roll)
    for seed in range(100):
        ns["random"] = _SameStream(np.random.default_rng(seed))
        pub = ~gen(n_masked).reshape(-1)
        got = make_masks("inverse_capi", {"mask_ratio": ratio, "roll": roll}, np.random.default_rng(seed), 1, g)
        mine = np.zeros(n, dtype=bool)
        mine[got["vis"][0].numpy()] = True
        assert np.array_equal(mine, pub), seed
        assert int(mine.sum()) == n - n_masked and sorted(got["hid"][0].tolist()) == np.flatnonzero(~mine).tolist()


@pytest.mark.parametrize("n_masked,ratio", [(127, 0.05), (166, 0.05), (32, 0.1), (48, 0.2), (100, 0.07)])
def test_n_pred_int_is_the_public_formula_and_ceil_is_the_default(n_masked, ratio):
    from pathssl.masking import n_pred
    from pathssl.train.jepa import CAPI_QUERY, CJ_QUERY

    if not (PUBLIC / "data.py").is_file():
        pytest.fail("公開コードの data.py がない")
    ns = _public_data()
    g = 16
    n_tokens = g * g
    mask_ratio = n_masked / n_tokens
    gen = ns["InverseBlockMasking"]((g, g), roll=True)
    samples = [(torch.zeros(3, 4, 4),) for _ in range(3)]
    torch.manual_seed(0)
    out = ns["collate_data_and_cast"](samples, torch.float32, mask_ratio, n_tokens, gen, ratio)
    assert int(n_tokens * mask_ratio) == n_masked
    assert out["predict_indices"].numel() == 3 * n_pred("int", n_masked, ratio)
    assert CAPI_QUERY[1] == CJ_QUERY[1] == "ceil"  # 学習の既定は今の式のまま


# ---------------------------------------------------------------------------- 6. 共通の値


def test_base_config_takes_the_public_values_except_resources():
    """``configs/train/base.yaml`` の値が公開コードの ``default_pretrain_config.yaml`` と同じ（資源で移した値: バッチ，
    学習率，weight decay，EMA の係数，K，長さ，大きさと，公開コードから変えた値: 予測する位置の割合，warmup を除く）．"""
    from pathssl.backbone import spec_from_dict
    from pathssl.train.config import load_train_config
    from tests.support import golden as G

    p = yaml.safe_load((PUBLIC / "default_pretrain_config.yaml").read_text(encoding="utf-8"))
    cfg = load_train_config([G.CURRENT_BASE])
    ca, o, m = cfg["ca"], cfg["optim"], cfg["model"]
    pc, po, pd = p["capi"], p["optim"], p["data"]
    assert (ca["temp_teacher"], ca["temp_student"], ca["sinkhorn_iters"]) == (
        pc["clustering_kwargs"]["target_temp"], pc["clustering_kwargs"]["pred_temp"], pc["clustering_kwargs"]["n_sk_iter"])
    assert pc["student_temp"] == ca["temp_student"]
    assert cfg["mask"]["mask_ratio"] == pd["mask_ratio"]
    # 予測する位置の割合は公開コードの 0.05 から 0.2 に変えた（CAPI の著者が 0.05 は低すぎると述べている．公開リポジトリの issue #11）
    assert (cfg["query"]["ratio"], pd["prediction_subsampling"]) == (0.2, 0.05)
    assert cfg["mask"]["kind"] == "inverse_capi" and pd["masking_generator"] == "InverseBlock"
    assert cfg["mask"]["roll"] == pd["masking_generator_kwargs"]["roll"]
    assert m["drop_path"] == p["model"]["transformers_kwargs"]["drop_path_rate"]
    assert (o["lr_truncate_cos"], o["min_lr"]) == (po["lr_schedule"]["truncate_cos"], po["lr_schedule"]["final_value"])
    # warmup は公開コードの 10% から 15% に長くした（CAPI の著者は warmup が速すぎると学習が不健全になると述べている．
    # 公開リポジトリの issue #19）
    assert (o["warmup"], po["lr_schedule"]["warmup_iters"] / po["total_iters"]) == (0.15, 0.1)
    assert o["betas"] == po["optimizer_kwargs"]["betas"]
    assert ca["patch_embed_lr_scale"] == po["patch_embed_lr_mult"] and o["norm_wd_scale"] == po["layernorm_wd_mult"]
    assert ca["centroid_lr_scale"] == pc["clustering_optimizer"]["lr_schedule"]["base_value"] / po["lr_schedule"]["base_value"]
    assert ca["centroid_wd_scale"] * po["weight_decay"] == pytest.approx(0.01)  # 公開コードのクラスタリングは AdamW の既定
    spec = spec_from_dict(m)  # predictor は幅・ヘッドが encoder と同じで深さが半分（公開コードは ViT-L の 24 と 12）
    assert p["model"]["decoder_kwargs"]["depth"] * 2 == p["model"]["encoder_kwargs"]["depth"]
    assert (ca["pred_dim"], ca["pred_heads"], ca["pred_depth"] * 2) == (spec.width, spec.heads, spec.depth)
    assert ca["sk_groups"] is None and o["schedule"] == "capi" and cfg["query"]["count"] == "int"
