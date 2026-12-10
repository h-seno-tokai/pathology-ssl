"""kaiko.ai の ViT-S/16（``kind: kaiko_vits16``）．

公式の読み込み方（torch.hub の ``vits16``）と比べる試験は，hub の置き場（``torch.hub.get_dir()``．``TORCH_HOME`` で変えられる）に
``kaiko-ai/towards_large_pathology_fms`` の写し（``kaiko-ai_towards_large_pathology_fms_main``）と ``checkpoints/vits16.pth``
があるときだけ行う（ネットワークに出ない）．
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from pathssl.bench import images as I
from pathssl.bench.encoders import (KAIKO_VITS16_SHA256, TIMM_KINDS, Encoder, TimmTokens, build_backbone,
                                   build_kaiko_vits16, kaiko_vits16_model, make_tags)

HUB = Path(torch.hub.get_dir())
REPO = HUB / "kaiko-ai_towards_large_pathology_fms_main"
WEIGHTS = HUB / "checkpoints" / "vits16.pth"
need_weights = pytest.mark.skipif(not (REPO / "hubconf.py").is_file() or not WEIGHTS.is_file(),
                                  reason=f"kaiko の hub の写しか重みがない（{HUB}）")


def _images(n=6, seed=0):
    """224×224 の RGB．一様な乱数，滑らかな模様，白，黒を混ぜる．"""
    rng = np.random.default_rng(seed)
    out = [rng.integers(0, 256, (224, 224, 3), dtype=np.uint8) for _ in range(n - 3)]
    yy, xx = np.mgrid[0:224, 0:224]
    out.append(np.stack([(xx + yy) % 256, (2 * xx) % 256, (255 - yy) % 256], -1).astype(np.uint8))
    out.append(np.full((224, 224, 3), 255, np.uint8))
    out.append(np.zeros((224, 224, 3), np.uint8))
    return [Image.fromarray(a) for a in out]


def _official_input(images):
    """README の前処理（Resize 224，CenterCrop 224，0〜1，平均・標準偏差 0.5）．"""
    from torchvision.transforms import v2

    pre = v2.Compose([v2.ToImage(), v2.Resize(size=224), v2.CenterCrop(size=224), v2.ToDtype(torch.float32, scale=True),
                      v2.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))])
    return torch.stack([pre(im) for im in images])


@pytest.fixture(scope="module")
def official():
    m = torch.hub.load(str(REPO), "vits16", source="local")
    return m.eval()


@pytest.fixture(scope="module")
def ours():
    module, kind = build_backbone({"name": "kaiko-ViT-S16", "kind": "kaiko_vits16", "weights": str(WEIGHTS)},
                                  torch.device("cpu"))
    assert kind == "kaiko_vits16"
    for p in module.parameters():
        p.requires_grad_(False)
    enc = Encoder("kaiko-ViT-S16", module, kind)
    enc.tags = make_tags({"name": "kaiko-ViT-S16"}, enc.random)
    return enc


@need_weights
def test_weights_match_official_bit_for_bit(official, ours):
    a, b = official.state_dict(), ours.module.model.state_dict()
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]), k
    assert type(official) is type(ours.module.model)
    assert official.global_pool == ours.module.model.global_pool == "token"
    assert ours.dim == 384 and not ours.random and [t.name for t in ours.tags] == ["kaiko-ViT-S16"]


@need_weights
def test_cls_matches_official(official, ours):
    images = _images()
    x_off = _official_input(images)
    with torch.no_grad():
        ref = official(x_off)  # README の使い方: (B, 384)
        assert ref.shape == (len(images), 384)
        # 同じ入力なら，読み出し（forward_features の 0 番）は公式の出力とビット単位で同じ
        assert torch.equal(ours.module.model.forward_features(x_off)[:, 0], ref)
        # 評価の経路: ImageNet の標準化（images.to_input）→ 中で 0.5 に標準化し直す
        x_in = I.to_input(images)
        x_re = (x_in * ours.module.in_std + ours.module.in_mean - 0.5) / 0.5
        assert (x_re - x_off).abs().max() < 1e-6
        out = ours(x_in, ours.tags[0], 0)
    assert out["cls"].dtype == torch.float32 and out["cls"].shape == (len(images), 384)
    assert out["reg"].shape == (len(images), 0, 384) and out["patch"].shape == (len(images), 196, 384)
    diff = (out["cls"] - ref).abs().max().item()
    scale = ref.abs().max().item()
    assert diff < 1e-4 * max(scale, 1.0), (diff, scale)
    with torch.no_grad():
        t = official.forward_features(x_off)
    assert (out["patch"] - t[:, 1:]).abs().max().item() < 1e-4 * max(t.abs().max().item(), 1.0)


@need_weights
def test_tile_feature_writer_writes_the_cls(ours):
    from pathssl.bench.extract import TileFeatureWriter

    images = _images(5, seed=1)
    w = TileFeatureWriter([ours], 2, torch.device("cpu"))
    with torch.no_grad():
        w.add(images)
        w.flush()
        ref = ours(I.to_input(images), ours.tags[0], 0)["cls"].half()
    f = torch.cat(w.feats["kaiko-ViT-S16"])
    assert f.shape == (5, 384) and torch.allclose(f.float(), ref.float(), atol=1e-2, rtol=1e-3)


def test_kaiko_is_computed_in_float32_and_renormalized():
    assert "kaiko_vits16" in TIMM_KINDS
    torch.manual_seed(0)
    m = build_kaiko_vits16(pretrained=False).eval()
    assert m.registers == 0 and m.model.embed_dim == 384 and m.model.patch_embed.patch_size == (16, 16)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = m(x)
        x01 = x * torch.tensor(I.STD).view(1, 3, 1, 1) + torch.tensor(I.MEAN).view(1, 3, 1, 1)
        t = m.model.forward_features((x01 - 0.5) / 0.5)
    assert torch.equal(out["cls"], t[:, 0]) and torch.equal(out["patch"], t[:, 1:])
    enc = Encoder("k", m, "kaiko_vits16", make_tags({"name": "k"}, False))
    assert enc(x, enc.tags[0], 0)["cls"].dtype == torch.float32


def test_timm_tokens_without_renorm_is_unchanged():
    import timm

    m = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0)
    v = TimmTokens(m, 0).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.equal(v(x)["cls"], m.forward_features(x)[:, 0])
    assert not v.renorm and not hasattr(v, "in_mean")


def test_kaiko_weights_are_checked(tmp_path):
    with pytest.raises(FileNotFoundError):
        kaiko_vits16_model(tmp_path / "vits16.pth")
    bad = tmp_path / "bad.pth"
    torch.save({"x": torch.zeros(1)}, bad)
    with pytest.raises(ValueError, match="SHA-256"):
        kaiko_vits16_model(bad)
    assert len(KAIKO_VITS16_SHA256) == 64


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError, match="kind"):
        build_backbone({"name": "x", "kind": "kaiko_vitb16"}, torch.device("cpu"))
