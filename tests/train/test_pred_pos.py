"""CAPI 型の predictor の足す型の位置 ``ca.pred_pos``（sincos | encoder）の試験．

1. capi で ``ca.pred_pos`` が null か，sincos・encoder 以外の値なら学習を始めない．
2. sincos では基準の実装とビット単位で同じ出力（学習の forward と pool）．
3. encoder: query が mask_token + E[tgt_idx] で memory に位置を足さない，predictor の損失から backbone の pos_embed に勾配が来る，
   pool が ViT の forward で足している表と同じ表を使う（学習の格子と違う大きさも），保存→load_teacher→readout pred が保存前と一致．
4. ``ca.pred_pos_grad``（encoder のときは必ず真偽，sincos では null）: 偽なら学習の forward の出力は真と同じで，query に足す
   位置を通る勾配だけが止まる（forward の全出力の和で確かめる）．
5. ``ca.pred_pos_mem``（encoder のときは必ず真偽，sincos では null）: 真なら memory にも E[mem_idx] を足し（pool は全位置），
   pred_pos_grad が偽なら predictor が足す位置を通る勾配は query と memory のどちらからも来ない．
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml

from pathssl.backbone import CAPI_LAYOUT
from pathssl.ssl.cross_pos import cross_pos
from pathssl.eval.features import load_teacher
from pathssl.backbone import ViTSpec, build_vit, spec_from_dict
from pathssl.nn.norm import LN_EPS, RMS_EPS
from pathssl.ssl import CrossPredictor, capi_predictor, pred_pos_of
from pathssl.nn.pos.sincos import resize_table as _resize_pos
from tests.support.trainers import build_trainer

REPO = Path(__file__).resolve().parents[2]
SMALL = dict(width=32, depth=2, heads=2, img_size=64, registers=2)  # パッチ 16，格子 4
JEPA = {"pred_dim": 32, "pred_depth": 2, "pred_heads": 2, "n_clusters": 16, "pred_pos": "sincos"}
SPEC = ViTSpec(**SMALL)  # 学習する絶対位置の backbone（predictor の位置の解釈）


def _load(*files: str, overrides=()):
    from tests.support.trainers import load_cfg

    return load_cfg(*files, overrides=overrides)


# ---------------------------------------------------------------------------- 基準の実装（独立に書いた参照）


def _old_forward(p: CrossPredictor, mem, tgt_idx, mem_idx=None, prefix=None, return_feat=False):
    """``CrossPredictor.forward`` の参照．"""
    if mem_idx is not None:
        mem = mem + p.pos.mem_pos_embed[mem_idx]
    if prefix is not None:
        mem = torch.cat([prefix.to(mem.dtype), mem], dim=1)
    shape = tgt_idx.shape
    q = p.mask_token + p.pos.pos_embed[tgt_idx.reshape(shape[0], -1)]
    for blk in p.blocks:
        q = blk(q, mem)
    feat = p.norm(q)
    logits = p.head(feat).reshape(*shape, -1)
    return (logits, feat.reshape(*shape, -1)) if return_feat else logits


def _old_pool(p: CrossPredictor, prefix, patch):
    """``CrossPredictor.pool`` の参照．"""
    b, n, _ = patch.shape
    g = math.isqrt(n)
    dt = patch.dtype
    mem = torch.cat([prefix.to(dt), patch + _resize_pos(p.pos.mem_pos_embed, p.grid, g).to(dt)], dim=1)
    q = (p.mask_token + _resize_pos(p.pos.pos_embed, p.grid, g)).to(dt).expand(b, -1, -1)
    q = p.blocks[0](q, mem)
    if p.capi:
        return F.rms_norm(q.float(), (q.shape[-1],), eps=RMS_EPS).mean(1)
    return F.layer_norm(q.float(), (q.shape[-1],), eps=LN_EPS).mean(1)


def _enc_pool(p: CrossPredictor, prefix, patch, table):
    """encoder の位置での pool の手計算: query は mask_token + 表，記憶は位置を足さない encoder の出力．"""
    mem = torch.cat([prefix, patch], dim=1)
    q = (p.mask_token + table.reshape(1, -1, table.shape[-1])).expand(patch.shape[0], -1, -1)
    q = p.blocks[0](q, mem)
    norm = F.rms_norm if p.capi else F.layer_norm
    return norm(q.float(), (q.shape[-1],), eps=RMS_EPS if p.capi else LN_EPS).mean(1)


def _vit_table(vit, size: int) -> torch.Tensor:
    """ViT が size × size の画像のパッチに足す位置埋め込み (1, h·w, D) を，ViT のコードを通さずに作る（双三次補間）．"""
    g, d = vit.spec.grid, vit.spec.width
    pe = vit.pos_embed[:, vit._pe0:]
    h = size // vit.spec.patch
    if h == g:
        return pe
    x = F.interpolate(pe.reshape(1, g, g, d).permute(0, 3, 1, 2), size=(h, h), mode="bicubic", align_corners=False)
    return x.permute(0, 2, 3, 1).reshape(1, h * h, d)


def _keep_query(b: int, n: int, k: int, q: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    perm = torch.stack([torch.randperm(n, generator=g) for _ in range(b)])
    return perm[:, :k].sort(1).values, perm[:, k:k + q]


def _net(pred_pos: str, kind: str = "ca", grad: bool = True, mem: bool = False):
    """JEPANet（capi）．小さい capi の ViT．encoder なら ``pred_pos_grad`` に grad を，``pred_pos_mem`` に mem を与える
    （sincos は null）．"""
    from pathssl.train.jepa import JEPANet

    g = grad if pred_pos == "encoder" else None
    m = mem if pred_pos == "encoder" else None
    torch.manual_seed(0)
    vit = build_vit(ViTSpec(**SMALL, **CAPI_LAYOUT, readout="mean", drop_path=0.1))
    return JEPANet(vit, "capi", {**JEPA, "pred_pos": pred_pos, "pred_pos_grad": g, "pred_pos_mem": m})


def _inputs(net, b: int = 2, seed: int = 0):
    spec = net.backbone.spec
    n = spec.grid ** 2
    x = torch.randn(b, 3, spec.img_size, spec.img_size, generator=torch.Generator().manual_seed(seed))
    keep, query = _keep_query(b, n, n // 3, 5, seed)
    return x, keep, query


# ---------------------------------------------------------------------------- 1. 設定の確かめ


@pytest.mark.parametrize("name", ["ca-d12.yaml", "ca-d-s12-227m.yaml"])
@pytest.mark.parametrize("value", ["null", "rope", "learned", "''"])
def test_check_capi_config_rejects_bad_pred_pos(name, value):
    from pathssl.train.jepa import check_capi_config

    if value != "null":  # 取れない値は読み込みで止まる（null は CAPI 型の検査が止める）
        with pytest.raises(ValueError, match="pred_pos"):
            _load(name, overrides=[f"ca.pred_pos={value}"])
    cfg = _load(name)
    cfg["ca"]["pred_pos"] = yaml.safe_load(value)  # 読み込みの後の検査も止める
    with pytest.raises(SystemExit, match="pred_pos"):
        check_capi_config(cfg, spec_from_dict(cfg["model"]))


@pytest.mark.parametrize("value", ["sincos", "encoder"])
def test_check_capi_config_accepts_pred_pos(value):
    from pathssl.train.jepa import check_capi_config

    for name in ("ca-d12.yaml", "ca-d-s12-227m.yaml"):
        extra = ["ca.pred_pos_grad=true", "ca.pred_pos_mem=false"] if value == "encoder" else []
        cfg = _load(name, overrides=[f"ca.pred_pos={value}", *extra])
        check_capi_config(cfg, spec_from_dict(cfg["model"]))


def test_trainer_does_not_start_with_null_pred_pos(tmp_path):
    cfg = _load("ca-d12.yaml", overrides=["ca.pred_pos=null"])
    with pytest.raises(SystemExit, match="pred_pos"):
        build_trainer(cfg, tmp_path, torch.device("cpu"))


def test_capi_predictor_reads_pred_pos():
    with pytest.raises(ValueError):
        pred_pos_of({}, "learned")  # キーが無ければ止める
    assert capi_predictor(32, 4, JEPA, spec=SPEC).pred_pos == "sincos"
    enc = {**JEPA, "pred_pos": "encoder", "pred_pos_mem": False, "pred_pos_grad": True}
    assert capi_predictor(32, 4, enc, spec=SPEC).pred_pos == "encoder"
    for bad in (None, "rope", "learned"):
        with pytest.raises(ValueError):
            capi_predictor(32, 4, {**JEPA, "pred_pos": bad}, spec=SPEC)
    with pytest.raises(ValueError):
        cross_pos("rope", 32, 32, 4)


# ---------------------------------------------------------------------------- 2. sincos は参照と同じ


@pytest.mark.parametrize("capi", [False, True])
def test_sincos_predictor_bitwise_unchanged(capi):
    torch.manual_seed(0)
    p = CrossPredictor(32, 32, 2, 2, 4, n_out=16, capi=capi, drop_path=0.2, pos=cross_pos("sincos", 32, 32, 4))
    mem, prefix = torch.randn(3, 6, 32), torch.randn(3, 2, 32)
    mem_idx, tgt = _keep_query(3, 16, 6, 4)
    for train in (False, True):
        p.train(train)
        for kw in ({"mem_idx": mem_idx, "prefix": prefix}, {"prefix": prefix}, {"mem_idx": mem_idx}, {}):
            torch.manual_seed(1)
            got = p(mem, tgt, return_feat=True, **kw)
            torch.manual_seed(1)
            want = _old_forward(p, mem, tgt, return_feat=True, **kw)
            assert all(torch.equal(a, b) for a, b in zip(got, want))
    p.eval()
    with torch.no_grad():
        for n in (16, 36, 9):  # 学習の格子と，補間する大きさ
            patch = torch.randn(3, n, 32)
            assert torch.equal(p.pool(prefix, patch), _old_pool(p, prefix, patch))


@pytest.mark.parametrize("kind", ["ca"])
def test_sincos_training_forward_bitwise_unchanged(kind):
    """JEPANet の capi の forward（drop path の乱数も含めて）が基準の predictor の呼び方と同じ値になる．"""
    net = _net("sincos", kind).train()
    x, keep, query = _inputs(net)
    torch.manual_seed(5)
    out = net(x, keep, query)
    torch.manual_seed(5)
    if kind == "ca":
        o = net.backbone(x, keep=keep)
        assert torch.equal(out["pred"], _old_forward(net.predictor, o["patch"], query, keep, o["prefix"]))
    else:
        o = net.backbone(x, keep=keep, layers=net.mu_blocks)
        logits, _ = _old_forward(net.predictor, o["patch"], query, keep, o["prefix"], return_feat=True)
        assert torch.equal(out["q_logits"][0], logits)


@pytest.mark.parametrize("size", [64, 96])
def test_sincos_vit_readout_pred_bitwise_unchanged(size):
    torch.manual_seed(0)
    vit = build_vit(ViTSpec(**SMALL, **CAPI_LAYOUT, readout="pred")).eval()
    vit.pooler = capi_predictor(32, 4, {**JEPA, "pred_pos": "sincos"}, capi=True, spec=vit.spec).eval()
    with torch.no_grad():
        out = vit(torch.randn(2, 3, size, size))
        assert torch.equal(out["cls"], _old_pool(vit.pooler, out["prefix"], out["patch"]))


# ---------------------------------------------------------------------------- 3. encoder


def _nan_sincos(p: CrossPredictor) -> None:
    """sin-cos の buffer を NaN にする（使えば出力が NaN になる）．encoder の位置の部品は sin-cos の表を持たない．"""
    assert p.pred_pos != "encoder" or not any(hasattr(p.pos, k) for k in ("pos_embed", "mem_pos_embed"))
    for k in ("pos_embed", "mem_pos_embed"):
        if hasattr(p.pos, k):
            getattr(p.pos, k).fill_(float("nan"))


@pytest.mark.parametrize("capi", [False, True])
def test_encoder_query_and_memory(capi):
    torch.manual_seed(0)
    p = CrossPredictor(32, 32, 2, 2, 4, n_out=16, capi=capi, pos=cross_pos("encoder", 32, 32, 4)).eval()
    _nan_sincos(p)
    table = torch.randn(16, 32)
    mem, prefix = torch.randn(3, 6, 32), torch.randn(3, 2, 32)
    _, tgt = _keep_query(3, 16, 6, 4)
    with torch.no_grad():
        logits, feat = p(mem, tgt, prefix=prefix, pos=table, return_feat=True)
        q = p.mask_token + table[tgt]  # query は mask_token + E[tgt_idx]
        m = torch.cat([prefix, mem], dim=1)  # memory には位置を足さない
        for blk in p.blocks:
            q = blk(q, m)
        assert torch.equal(feat, p.norm(q)) and torch.equal(logits, p.head(p.norm(q)))
        assert torch.isfinite(logits).all()  # sin-cos の buffer を使っていない
        assert torch.equal(p(mem, tgt, prefix=prefix, pos=table[None]), logits)  # (1, N, D) でも同じ
        # memory が位置を持たないので，見せたパッチの並びを入れ替えても予測は変わらない
        perm = torch.randperm(6)
        assert torch.allclose(p(mem[:, perm], tgt, prefix=prefix, pos=table), logits, atol=1e-6)
        # 表を変えれば予測が変わる（表を使っている．LayerNorm は全成分に同じ定数を足しても消すので乱数でずらす）
        assert not torch.allclose(p(mem, tgt, prefix=prefix, pos=table + torch.randn_like(table)), logits)
        # 多次元の tgt_idx
        tgt2 = tgt.reshape(3, 2, 2)
        assert torch.equal(p(mem, tgt2, prefix=prefix, pos=table).reshape(3, 4, -1), logits)
    with pytest.raises(ValueError):
        p(mem, tgt, prefix=prefix)  # 表がない
    with pytest.raises(ValueError):
        p(mem, tgt, mem_idx=tgt, pos=table)  # memory の位置は渡さない
    s = CrossPredictor(32, 32, 2, 2, 4, n_out=16, capi=capi, pos=cross_pos("sincos", 32, 32, 4))
    with pytest.raises(ValueError):
        s(mem, tgt, pos=table)  # sincos に表は渡さない
    with pytest.raises(ValueError):
        s.pool(prefix, torch.randn(3, 16, 32), pos=table)
    with pytest.raises(ValueError):
        p.pool(prefix, torch.randn(3, 16, 32))
    with pytest.raises(ValueError):
        p.pool(prefix, torch.randn(3, 16, 32), pos=torch.randn(9, 32))  # 表の位置の数が違う


def test_encoder_predictor_loss_reaches_pos_embed_only_at_queries():
    """memory を切り離すと，predictor の損失から pos_embed に来る勾配は予測する位置の行だけに 0 でない値を持つ（sincos は来ない）．"""
    net = _net("encoder", "ca")
    x, keep, query = _inputs(net)
    o = net.backbone(x, keep=keep)
    pos = net.backbone.patch_pos_embed(x)
    net.predictor(o["patch"].detach(), query, prefix=o["prefix"].detach(), pos=pos).square().sum().backward()
    g = net.backbone.pos_embed.grad[0]
    nz = set(torch.nonzero(g.abs().sum(-1)).flatten().tolist())
    assert nz == set(query.flatten().tolist())
    s = _net("sincos", "ca")
    o = s.backbone(x, keep=keep)
    s.predictor(o["patch"].detach(), query, mem_idx=keep, prefix=o["prefix"].detach()).square().sum().backward()
    assert s.backbone.pos_embed.grad is None


@pytest.mark.parametrize("kind", ["ca"])
def test_encoder_training_forward_grad_to_pos_embed(kind, monkeypatch):
    """学習の forward（capi）で，predictor の query の側から student の pos_embed に勾配が流れる:
    表を切り離した forward との勾配の差が 0 でなく，予測する位置の行だけにある．"""
    net = _net("encoder", kind).eval()  # drop path の乱数をそろえるため eval（勾配は計算する）
    x, keep, query = _inputs(net)

    def grad():
        net.zero_grad(set_to_none=True)
        out = net(x, keep, query)
        (out["pred"] if kind == "ca" else out["q_logits"][0]).square().sum().backward()
        return net.backbone.pos_embed.grad[0].clone()

    full = grad()
    orig = net.backbone.patch_pos_embed
    monkeypatch.setattr(net.backbone, "patch_pos_embed", lambda img: orig(img).detach())
    cut = grad()
    diff = (full - cut).abs().sum(-1)
    assert diff.max() > 0
    assert set(torch.nonzero(diff).flatten().tolist()) <= set(query.flatten().tolist())
    monkeypatch.undo()
    # 学習の forward は student の backbone の表を，ビュー（画像の格子）の大きさで使う
    seen = []
    fwd = net.predictor.forward

    def spy(*a, **kw):
        seen.append(kw.get("pos"))
        assert kw.get("mem_idx") is None
        return fwd(*a, **kw)

    monkeypatch.setattr(net.predictor, "forward", spy)
    net(x, keep, query)
    assert len(seen) == 1 and seen[0] is not None
    assert torch.equal(seen[0], net.backbone.pos_embed[:, net.backbone._pe0:])


@pytest.mark.parametrize("capi", [False, True])
@pytest.mark.parametrize("size", [64, 96, 48])
def test_encoder_pool_uses_vit_table(capi, size, monkeypatch):
    """readout pred の pool が，ViT の forward でパッチに足した表と同じ表（格子が違えば同じ双三次補間）を使う．"""
    torch.manual_seed(0)
    vit = build_vit(ViTSpec(**SMALL, **(CAPI_LAYOUT if capi else {}), readout="pred")).eval()
    with torch.no_grad():
        vit.pos_embed.normal_()  # 補間の差が見えるように
    vit.pooler = capi_predictor(32, 4, {**JEPA, "pred_pos": "encoder", "pred_pos_mem": False, "pred_pos_grad": True}, capi=capi, spec=vit.spec).eval()
    _nan_sincos(vit.pooler)
    tables, pools = [], []
    orig_pp, orig_pool = vit._pos_patches, vit.pooler.pool
    monkeypatch.setattr(vit, "_pos_patches", lambda h, w: tables.append(orig_pp(h, w)) or tables[-1])
    monkeypatch.setattr(vit.pooler, "pool", lambda prefix, patch, pos=None: pools.append(pos) or orig_pool(prefix, patch, pos=pos))
    with torch.no_grad():
        out = vit(torch.randn(2, 3, size, size))
        want = _vit_table(vit, size)
        assert len(tables) == 2 and len(pools) == 1  # tokens で足した表と pool に渡した表
        assert torch.equal(tables[0], want) and torch.equal(pools[0], tables[0])
        assert torch.isfinite(out["cls"]).all()
        assert torch.allclose(out["cls"], _enc_pool(vit.pooler, out["prefix"], out["patch"], want), atol=1e-6)


def _save_ckpt(path: Path, jepa: dict, capi: bool = True):
    torch.manual_seed(0)
    vit = build_vit(ViTSpec(**SMALL, **(CAPI_LAYOUT if capi else {}), readout="mean"))
    with torch.no_grad():
        vit.pos_embed.normal_()
    pos = jepa.get("pred_pos") if jepa.get("pred_pos") in ("sincos", "encoder") else "sincos"  # 不正な値は保存する設定だけに書く
    mem = {"pred_pos_mem": jepa.get("pred_pos_mem", False)} if pos == "encoder" else {}
    pred = capi_predictor(32, 4, {**JEPA, "pred_pos": pos, **mem}, capi=capi, spec=vit.spec)
    teacher = {f"backbone.{k}": v for k, v in vit.state_dict().items()}
    teacher.update({f"predictor.{k}": v for k, v in pred.state_dict().items()})
    layout = CAPI_LAYOUT if capi else {}
    cfg = {"version": 2, "model": {**SMALL, **layout, "readout": "mean"}, "ssl": {"method": "ca"}, "ca": {**JEPA, **jepa}}
    torch.save({"config": cfg, "teacher": teacher}, path)
    vit.spec = dataclasses.replace(vit.spec, readout="pred")
    vit.pooler = pred
    return vit.eval(), pred.eval()


@pytest.mark.parametrize("capi", [False, True])
def test_encoder_checkpoint_roundtrip(tmp_path, capi):
    path = tmp_path / "teacher.pt"
    vit, pred = _save_ckpt(path, {**JEPA, "pred_pos": "encoder", "pred_pos_mem": False, "pred_pos_grad": True}, capi)
    bb, cfg = load_teacher(path, torch.device("cpu"))
    assert bb.spec.readout == "pred" and bb.pooler.pred_pos == "encoder" and cfg["ca"]["pred_pos"] == "encoder"
    with torch.no_grad():
        for size in (64, 96):
            x = torch.randn(2, 3, size, size)
            before = vit(x)
            after = bb(x)
            assert torch.equal(after["cls"], before["cls"])
            assert torch.equal(before["cls"], pred.pool(before["prefix"], before["patch"], pos=vit.patch_pos_embed(x)))


# ---------------------------------------------------------------------------- 4. ca.pred_pos_grad


@pytest.mark.parametrize("pred_pos,value", [("encoder", "null"), ("encoder", "1"), ("encoder", "yes_"), ("encoder", "0"),
                                            ("sincos", "true"), ("sincos", "false")])
def test_check_capi_config_rejects_bad_pred_pos_grad(pred_pos, value):
    from pathssl.train.jepa import JEPANet, check_capi_config

    for name in ("ca-d12.yaml", "ca-d-s12-227m.yaml"):
        mem = "false" if pred_pos == "encoder" else "null"
        over = [f"ca.pred_pos={pred_pos}", f"ca.pred_pos_mem={mem}"]
        if not isinstance(yaml.safe_load(value), (bool, type(None))):  # 真偽でない値は読み込みで止まる
            with pytest.raises(ValueError, match="pred_pos_grad"):
                _load(name, overrides=[*over, f"ca.pred_pos_grad={value}"])
        cfg = _load(name, overrides=over)
        cfg["ca"]["pred_pos_grad"] = yaml.safe_load(value)  # 読み込みの後の検査も止める
        with pytest.raises(SystemExit, match="pred_pos_grad"):
            check_capi_config(cfg, spec_from_dict(cfg["model"]))
        with pytest.raises(ValueError, match="pred_pos_grad"):
            JEPANet(build_vit(spec_from_dict(cfg["model"])), "capi", cfg["ca"])


def test_trainer_does_not_start_without_pred_pos_grad(tmp_path):
    cfg = _load("ca-d12.yaml", overrides=["ca.pred_pos=encoder", "ca.pred_pos_mem=false", "ca.pred_pos_grad=null"])
    with pytest.raises(SystemExit, match="pred_pos_grad"):
        build_trainer(cfg, tmp_path, torch.device("cpu"))


def _all_outputs(out) -> torch.Tensor:
    """学習の forward の出力（テンソルとテンソルのリスト）の 2 乗の和．predictor の出力を使うすべての経路（CJ の q_logits の全層，
    struct，mid_heads，CA の ctx など）を損失に入れる．"""
    ts = []
    for v in out.values():
        for t in (v if isinstance(v, (list, tuple)) else [v]):
            if torch.is_tensor(t) and t.is_floating_point():
                ts.append(t.float().square().sum())
    return torch.stack(ts).sum()


@pytest.mark.parametrize("kind", ["ca"])
def test_pred_pos_grad_false_stops_only_predictor_grad(kind, monkeypatch):
    """偽: 学習の forward の出力は真とビット単位で同じ．forward の全出力の和から逆伝播した pos_embed の勾配は，真で表を手で
    切り離したものとビット単位で同じで，真（切り離さない）とは予測する位置の行だけで違う．ほかのパラメータの勾配は真と同じ．"""
    x = None
    others = {}
    outs, grads = {}, {}
    for g in (True, False):
        net = _net("encoder", kind, grad=g).eval()
        assert net.pred_pos_grad is g
        if x is None:
            x, keep, query = _inputs(net)
        net.zero_grad(set_to_none=True)
        y = _all_outputs(net(x, keep, query))
        y.backward()
        outs[g], grads[g] = y.detach(), net.backbone.pos_embed.grad[0].clone()
        others[g] = {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None and n != "backbone.pos_embed"}
    assert torch.equal(outs[True], outs[False])
    assert others[True].keys() == others[False].keys()
    assert all(torch.equal(others[True][n], others[False][n]) for n in others[True])
    net = _net("encoder", kind, grad=True).eval()
    orig = net.backbone.patch_pos_embed
    monkeypatch.setattr(net.backbone, "patch_pos_embed", lambda img: orig(img).detach())
    _all_outputs(net(x, keep, query)).backward()
    assert torch.equal(grads[False], net.backbone.pos_embed.grad[0])
    diff = (grads[True] - grads[False]).abs().sum(-1)
    assert diff.max() > 0
    assert set(torch.nonzero(diff).flatten().tolist()) <= set(query.flatten().tolist())


def test_pred_pos_grad_false_predictor_loss_gives_no_pos_embed_grad():
    """偽: memory を切り離して predictor の出力だけから逆伝播すると，pos_embed に勾配が来ない（真なら来る）．"""
    for g in (True, False):
        net = _net("encoder", "ca", grad=g)
        x, keep, query = _inputs(net)
        o = net.backbone(x, keep=keep)
        kw = net._pred_pos_kw(x, keep, query, o)
        assert set(kw) == {"pos"} and kw["pos"].requires_grad is g
        net.predictor(o["patch"].detach(), query, prefix=o["prefix"].detach(), **kw).square().sum().backward()
        got = net.backbone.pos_embed.grad
        assert (got is not None and got.abs().sum() > 0) if g else got is None


# ---------------------------------------------------------------------------- 5. ca.pred_pos_mem


@pytest.mark.parametrize("pred_pos,value", [("encoder", "null"), ("encoder", "1"), ("encoder", "yes_"),
                                            ("sincos", "true"), ("sincos", "false")])
def test_check_capi_config_rejects_bad_pred_pos_mem(pred_pos, value):
    from pathssl.train.jepa import JEPANet, check_capi_config

    for name in ("ca-d12.yaml", "ca-d-s12-227m.yaml"):
        grad = ["ca.pred_pos_grad=false"] if pred_pos == "encoder" else ["ca.pred_pos_grad=null"]
        if not isinstance(yaml.safe_load(value), (bool, type(None))):  # 真偽でない値は読み込みで止まる
            with pytest.raises(ValueError, match="pred_pos_mem"):
                _load(name, overrides=[f"ca.pred_pos={pred_pos}", *grad, f"ca.pred_pos_mem={value}"])
        cfg = _load(name, overrides=[f"ca.pred_pos={pred_pos}", *grad])
        cfg["ca"]["pred_pos_mem"] = yaml.safe_load(value)  # 読み込みの後の検査も止める
        with pytest.raises(SystemExit, match="pred_pos_mem"):
            check_capi_config(cfg, spec_from_dict(cfg["model"]))
        with pytest.raises(ValueError, match="pred_pos_mem"):
            JEPANet(build_vit(spec_from_dict(cfg["model"])), "capi", cfg["ca"])


def test_trainer_does_not_start_without_pred_pos_mem(tmp_path):
    cfg = _load("ca-d12.yaml", overrides=["ca.pred_pos=encoder", "ca.pred_pos_grad=false", "ca.pred_pos_mem=null"])
    with pytest.raises(SystemExit, match="pred_pos_mem"):
        build_trainer(cfg, tmp_path, torch.device("cpu"))


@pytest.mark.parametrize("capi", [False, True])
def test_pos_mem_query_and_memory(capi):
    torch.manual_seed(0)
    p = CrossPredictor(32, 32, 2, 2, 4, n_out=16, capi=capi, pos=cross_pos("encoder", 32, 32, 4, pos_mem=True)).eval()
    _nan_sincos(p)
    table = torch.randn(16, 32)
    mem, prefix = torch.randn(3, 6, 32), torch.randn(3, 2, 32)
    keep, tgt = _keep_query(3, 16, 6, 4)
    with torch.no_grad():
        logits, feat = p(mem, tgt, mem_idx=keep, prefix=prefix, pos=table, return_feat=True)
        q = p.mask_token + table[tgt]
        m = torch.cat([prefix, mem + table[keep]], dim=1)  # memory に E[mem_idx] を足す
        for blk in p.blocks:
            q = blk(q, m)
        assert torch.equal(feat, p.norm(q)) and torch.equal(logits, p.head(p.norm(q)))
        assert torch.isfinite(logits).all()
        assert torch.equal(p(mem, tgt, mem_idx=keep, prefix=prefix, pos=table[None]), logits)
        # memory が位置を持つので，見せたパッチの並びと位置を一緒に入れ替えれば同じ，位置だけ入れ替えれば変わる
        perm = torch.randperm(6)
        assert torch.allclose(p(mem[:, perm], tgt, mem_idx=keep[:, perm], prefix=prefix, pos=table), logits, atol=1e-6)
        assert not torch.allclose(p(mem, tgt, mem_idx=keep[:, perm], prefix=prefix, pos=table), logits, atol=1e-4)
        # pool: 全位置の表を memory と query に足す
        patch = torch.randn(3, 16, 32)
        mq = torch.cat([prefix, patch + table[None]], dim=1)
        qq = p.blocks[0]((p.mask_token + table[None]).expand(3, -1, -1), mq)
        norm = F.rms_norm if capi else F.layer_norm
        want = norm(qq.float(), (qq.shape[-1],), eps=RMS_EPS if capi else LN_EPS).mean(1)
        assert torch.equal(p.pool(prefix, patch, pos=table), want)
    with pytest.raises(ValueError, match="mem_idx"):
        p(mem, tgt, prefix=prefix, pos=table)  # pos_mem には見せた位置が要る
    q0 = CrossPredictor(32, 32, 2, 2, 4, n_out=16, capi=capi, pos=cross_pos("encoder", 32, 32, 4)).eval()
    with pytest.raises(ValueError, match="mem_idx"):
        q0(mem, tgt, mem_idx=keep, prefix=prefix, pos=table)  # pos_mem でなければ渡さない


@pytest.mark.parametrize("kind", ["ca"])
def test_pos_mem_training_forward(kind, monkeypatch):
    """学習の forward: pos_mem なら predictor に student の表と見せたパッチの番号 keep を渡す．pred_pos_grad が偽なら，
    forward の全出力の和の pos_embed の勾配は，表を手で切り離したものとビット単位で同じ（query と memory のどちらの位置からも
    勾配が来ない）で，真とは違う．出力は真と偽で同じ．"""
    seen = []
    outs, grads = {}, {}
    for g in (True, False):
        net = _net("encoder", kind, grad=g, mem=True).eval()
        assert net.predictor.pos_mem is True
        x, keep, query = _inputs(net)
        fwd = net.predictor.forward

        def spy(*a, _fwd=fwd, **kw):
            seen.append((kw.get("pos"), kw.get("mem_idx")))
            return _fwd(*a, **kw)

        monkeypatch.setattr(net.predictor, "forward", spy)
        y = _all_outputs(net(x, keep, query))
        y.backward()
        monkeypatch.undo()
        outs[g], grads[g] = y.detach(), net.backbone.pos_embed.grad[0].clone()
        pos, mi = seen[-1]
        assert torch.equal(mi, keep) and torch.equal(pos, net.backbone.pos_embed[:, net.backbone._pe0:])
        assert pos.requires_grad is g
    assert torch.equal(outs[True], outs[False])
    net = _net("encoder", kind, grad=True, mem=True).eval()
    x, keep, query = _inputs(net)
    orig = net.backbone.patch_pos_embed
    monkeypatch.setattr(net.backbone, "patch_pos_embed", lambda img: orig(img).detach())
    _all_outputs(net(x, keep, query)).backward()
    assert torch.equal(grads[False], net.backbone.pos_embed.grad[0])
    diff = (grads[True] - grads[False]).abs().sum(-1)
    assert diff.max() > 0
    # 真のとき，memory の位置からも勾配が来る（予測する位置でない，見せたパッチの行にも差がある）
    assert set(torch.nonzero(diff).flatten().tolist()) & set(keep.flatten().tolist())
    # pos_mem の有無で出力が変わる（memory に位置を足している）
    net0 = _net("encoder", kind, grad=False, mem=False).eval()
    net1 = _net("encoder", kind, grad=False, mem=True).eval()
    pick = (lambda o: o["pred"]) if kind == "ca" else (lambda o: o["q_logits"][0])
    with torch.no_grad():
        assert not torch.equal(pick(net0(x, keep, query)), pick(net1(x, keep, query)))


@pytest.mark.parametrize("capi", [False, True])
@pytest.mark.parametrize("size", [64, 96])
def test_pos_mem_pool_uses_vit_table_and_roundtrip(tmp_path, capi, size):
    """readout pred の pool が ViT の表を query と memory の両方に足し，保存→load_teacher で同じ特徴になる．"""
    path = tmp_path / "teacher.pt"
    vit, pred = _save_ckpt(path, {**JEPA, "pred_pos": "encoder", "pred_pos_mem": True}, capi)
    assert pred.pos_mem is True
    bb, cfg = load_teacher(path, torch.device("cpu"))
    assert bb.pooler.pos_mem is True
    with torch.no_grad():
        x = torch.randn(2, 3, size, size)
        before, after = vit(x), bb(x)
        assert torch.equal(after["cls"], before["cls"])
        table = _vit_table(vit, size)
        p = bb.pooler
        mq = torch.cat([before["prefix"], before["patch"] + table], dim=1)
        qq = p.blocks[0]((p.mask_token + table).expand(2, -1, -1), mq)
        norm = F.rms_norm if capi else F.layer_norm
        want = norm(qq.float(), (qq.shape[-1],), eps=RMS_EPS if capi else LN_EPS).mean(1)
        assert torch.allclose(before["cls"], want, atol=1e-6)
        assert not torch.allclose(before["cls"], _enc_pool(p, before["prefix"], before["patch"], table), atol=1e-4)


