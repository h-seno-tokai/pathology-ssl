import numpy as np
import pandas as pd
import pytest
import torch

from pathssl.bench.encoders import Encoder, Tag, TimmTokens
from pathssl.patch import nucleus_head as H
from pathssl.patch import nucleus_types as N


def _data(n_img=4):
    rng = np.random.default_rng(0)
    imgs, rows, pix = [], [], []
    for i in range(n_img):
        imgs.append(rng.integers(0, 255, (300, 300, 3)).astype(np.uint8))
        for k in range(3):
            cy, cx = rng.integers(40, 260, 2)
            rr, cc = N.fill_contour([(cx - 5, cy - 4), (cx + 6, cy - 4), (cx + 6, cy + 7), (cx - 5, cy + 7)], 300, 300)
            rows.append({"image": i, "nucleus": k, "case": f"c{i}", "label": (i + k) % 4, "cy": rr.mean(), "cx": cc.mean(),
                         "left": cc.min(), "right": cc.max(), "top": rr.min(), "bottom": rr.max()})
            pix.append(np.stack([rr, cc], 1).astype(np.int16))
    off = np.concatenate([[0], np.cumsum([len(p) for p in pix])])
    return {"classes": ["a", "b", "c", "d"], "images": np.stack(imgs), "image_names": [f"i{i}" for i in range(n_img)],
            "image_case": [f"c{i}" for i in range(n_img)], "nuclei": pd.DataFrame(rows).to_dict("list"),
            "pix_off": off, "pix": np.concatenate(pix)}


def test_footprints_cover_pixels():
    d = _data()
    plan = N.eval_plan(d, 224)
    fps = H.footprints(d, plan, 224, 16)
    for s, (ids, g) in enumerate(fps):
        j = s // H.VIEWS
        n = d["pix_off"][j + 1] - d["pix_off"][j]
        assert np.isclose(g[:, 2].sum() * 14 ** 2, n)
        assert (np.abs(g[:, :2]) < 3).all()
    # 回転と反転で覆うトークンの数は変わらないことがあるが，画素の数は同じ
    assert len(fps) == 12 * 8


@pytest.mark.eval_golden
def test_extract_and_train(tmp_path):
    import timm

    torch.manual_seed(0)
    m = timm.create_model("vit_tiny_patch16_224", pretrained=False, reg_tokens=2, num_classes=0, depth=3).eval()
    enc = Encoder("t", TimmTokens(m, 2), "uni2h", [Tag("t")])
    d = _data()
    H.extract_layers(enc, enc.tags[0], d, tmp_path, torch.device("cpu"), batch=16, log=lambda s: None)
    src = H.LayerTokens(tmp_path)
    assert src.feats.shape[1:] == (3, m.embed_dim) and src.n_kinds == 4
    b = src.batch(np.array([0, 9]))
    assert b["x"].shape[0] == 2 and (b["kind"][~b["pad"]] <= 3).all()
    # 保存した行が ViT のブロックの出力と一致する（サンプル 0: 核 0，変換なし）
    plan = N.eval_plan(d, 224)
    y0, x0 = plan["y0"][0], plan["x0"][0]
    x = torch.from_numpy(d["images"][0, y0:y0 + 224, x0:x0 + 224]).permute(2, 0, 1)[None].float() / 255
    x = (x - torch.tensor(N.MEAN).view(1, 3, 1, 1)) / torch.tensor(N.STD).view(1, 3, 1, 1)
    outs = []
    hk = [blk.register_forward_hook(lambda mm, i, o: outs.append(o)) for blk in m.blocks]
    with torch.no_grad():
        m.forward_features(x)
    [h.remove() for h in hk]
    a, e = src.off[0], src.off[1]
    assert torch.allclose(torch.from_numpy(np.asarray(src.feats[a:a + 3], dtype=np.float32)),
                          torch.stack([o[0, :3] for o in outs], 1), atol=2e-2)
    st = {"dim": 32, "depth": 1, "heads": 4, "drop": 0.0, "lr": 1e-3, "weight_decay": 0.0, "batch": 16, "epochs": 2,
          "warmup_epochs": 1}
    folds = [["c0"], ["c1"]]
    r = H.run(src, d, folds, torch.device("cpu"), st, inner=2, fold_ids=[1], log=lambda s: None)
    assert len(r["folds"]) == 1 and len(r["nuclei"]) == 3 and set(r["curves"].inner) == {0, 1, 2}
    src2 = H.LayerTokens(tmp_path, "pool")
    b2 = src2.batch(np.array([0, 1, 2]))
    assert b2["x"].shape[1] == 3
    from tests.support import eval_golden as EG

    EG.check("patch_nucleus_head", {"tokens": EG.tree_digest(tmp_path, str(tmp_path)), "run": EG.digest(r, str(tmp_path)),
                                    "batch": EG.digest(b), "pool": EG.digest(b2)})


@pytest.mark.eval_golden
def test_extract_vit(tmp_path):
    from pathssl.backbone import ViT, spec_from_dict

    torch.manual_seed(0)
    vit = ViT(spec_from_dict({"preset": "D12", "depth": 2})).eval()
    enc = Encoder("v", vit, "vit", [Tag("v")])
    d = _data(2)
    H.extract_layers(enc, enc.tags[0], d, tmp_path, torch.device("cpu"), batch=8, log=lambda s: None)
    src = H.LayerTokens(tmp_path)
    assert src.feats.shape[1:] == (2, vit.spec.width) and src.n_kinds == vit.spec.n_prefix + 1
    plan = N.eval_plan(d, 224)
    y0, x0 = plan["y0"][0], plan["x0"][0]
    x = torch.from_numpy(d["images"][0, y0:y0 + 224, x0:x0 + 224]).permute(2, 0, 1)[None].float() / 255
    x = (x - torch.tensor(N.MEAN).view(1, 3, 1, 1)) / torch.tensor(N.STD).view(1, 3, 1, 1)
    with torch.no_grad():
        ref = torch.stack(vit(x, layers=[0, 1])["layers"], 1)[0]  # (L, トークン, D)
    p = vit.spec.n_prefix
    a = src.off[0]
    assert torch.allclose(torch.from_numpy(np.asarray(src.feats[a:a + p], dtype=np.float32)), ref[:, :p].transpose(0, 1),
                          atol=2e-2)
    from tests.support import eval_golden as EG

    EG.check("patch_nucleus_head_vit", EG.tree_digest(tmp_path, str(tmp_path)))



def test_extract_grid_follows_the_crop(tmp_path):
    """切り出しがモデルの構成の画像の大きさ（224）と違うとき（大きさを変えられる timm の ViT に 192），格子は 192 / 16 = 12 で，
    保存した核のトークンの行は，その切り出しを直に通したブロックの出力の同じ位置のトークン．"""
    import timm

    torch.manual_seed(0)
    m = timm.create_model("vit_tiny_patch16_224", pretrained=False, reg_tokens=2, num_classes=0, depth=2,
                          dynamic_img_size=True).eval()
    enc = Encoder("t", TimmTokens(m, 2), "kaiko_vits16", [Tag("t")])
    d = _data(2)
    size = 192
    H.extract_layers(enc, enc.tags[0], d, tmp_path, torch.device("cpu"), size=size, batch=8, log=lambda s: None)
    meta = np.load(tmp_path / "meta.npz")
    assert int(meta["grid"]) == size // 16 and int(meta["n_prefix"]) == 3
    src = H.LayerTokens(tmp_path)
    plan = N.eval_plan(d, size)
    fps = H.footprints(d, plan, size, size // 16)
    for s in (0, 3, H.VIEWS + 5):
        j, t = divmod(s, H.VIEWS)
        y0, x0 = plan["y0"][j], plan["x0"][j]
        c = torch.from_numpy(d["images"][plan["image"][j], y0:y0 + size, x0:x0 + size]).permute(2, 0, 1)
        x = N.dihedral(c, t)[None].float() / 255
        x = (x - torch.tensor(N.MEAN).view(1, 3, 1, 1)) / torch.tensor(N.STD).view(1, 3, 1, 1)
        outs = []
        hk = [blk.register_forward_hook(lambda mm, i, o: outs.append(o)) for blk in m.blocks]
        with torch.no_grad():
            m.forward_features(x)
        [h.remove() for h in hk]
        ref = torch.stack([o[0] for o in outs], 1)  # (トークン, L, D)
        assert ref.shape[0] == 3 + (size // 16) ** 2
        rows = np.concatenate([np.arange(3), fps[s][0] + 3])
        a, e = src.off[s], src.off[s + 1]
        assert e - a == len(rows)
        assert torch.allclose(torch.from_numpy(np.asarray(src.feats[a:e], dtype=np.float32)), ref[rows], atol=2e-2)


def test_extract_stops_on_a_crop_that_does_not_fit(tmp_path):
    import timm

    m = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, depth=1, dynamic_img_size=True).eval()
    enc = Encoder("t", TimmTokens(m, 0), "kaiko_vits16", [Tag("t")])
    with pytest.raises(ValueError, match="割り切れない"):
        H.extract_layers(enc, enc.tags[0], _data(1), tmp_path, torch.device("cpu"), size=200, log=lambda s: None)
    # 出力のトークンの数が切り出しの格子と合わない（たとえば入力を内部で 224 に揃えるモデル）なら止める
    fixed = Encoder("f", TimmTokens(m, 0), "kaiko_vits16", [Tag("f")])
    fixed.module.forward = lambda x: TimmTokens.forward(fixed.module, torch.nn.functional.interpolate(x, size=224))
    with pytest.raises(ValueError, match="トークンの数"):
        H.extract_layers(fixed, fixed.tags[0], _data(1), tmp_path / "f", torch.device("cpu"), size=192, log=lambda s: None)


@pytest.mark.gpu
def test_extract_and_train_cuda_fp16(tmp_path, monkeypatch):
    """float16 の自動混合精度（bfloat16 を持たない GPU の型）で，取り出しとヘッドの学習（損失の拡大あり）が最後まで動く．"""
    from pathssl.amp import ENV
    from pathssl.backbone import ViT, spec_from_dict

    monkeypatch.setenv(ENV, "fp16")
    dev = torch.device("cuda")
    torch.manual_seed(0)
    vit = ViT(spec_from_dict({"preset": "D12", "depth": 2})).to(dev).eval()
    enc = Encoder("v", vit, "vit", [Tag("v")])
    d = _data()
    H.extract_layers(enc, enc.tags[0], d, tmp_path, dev, batch=8, log=lambda s: None)
    src = H.LayerTokens(tmp_path)
    assert np.isfinite(np.asarray(src.feats, dtype=np.float32)).all()
    st = {"dim": 32, "depth": 1, "heads": 4, "drop": 0.0, "lr": 1e-3, "weight_decay": 0.0, "batch": 16, "epochs": 2,
          "warmup_epochs": 1}
    r = H.run(src, d, [["c0"], ["c1"]], dev, st, inner=2, fold_ids=[1], log=lambda s: None)
    assert np.isfinite(r["curves"]["loss"].to_numpy()).all()
    assert len(r["nuclei"]) == 3
