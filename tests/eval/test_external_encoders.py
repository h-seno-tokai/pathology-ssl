"""外のモデル（Virchow2，UNI2-h，kaiko ViT-S/16）の register の数と，出力のトークンの CLS・register・パッチの分け方．

重みは読まない: Virchow2 と UNI2-h は timm の ``create_model`` を同じ register の数の小さい ViT に差し替えて，作り方（timm に
渡す引数）と分け方を確かめる．kaiko は timm の組み込みの構成なので重みなしでそのまま作る．register の数はモデルカードの値
（Virchow2 は 4，UNI2-h は 8，kaiko ViT-S/16 は 0）．
"""

from __future__ import annotations

import pytest
import torch

import pathssl.eval.encoders as E

EXPECTED = {"virchow2": 4, "uni2h": 8, "kaiko_vits16": 0}


def test_register_counts_are_the_model_cards():
    assert (E.VIRCHOW2_REGISTERS, E.UNI2H_REGISTERS) == (EXPECTED["virchow2"], EXPECTED["uni2h"])


@pytest.mark.parametrize("kind", ["virchow2", "uni2h"])
def test_hub_models_split_cls_registers_and_patches(monkeypatch, kind):
    import timm

    seen = {}
    real = timm.create_model

    def fake(name, pretrained=False, **kw):
        seen.update(name=name, **kw)
        torch.manual_seed(0)
        reg = kw.get("reg_tokens", EXPECTED[kind])  # Virchow2 の hub の構成は register 4（timm に渡さない）
        return real("vit_tiny_patch16_224", pretrained=False, reg_tokens=reg, num_classes=0, depth=1,
                    no_embed_class=bool(kw.get("no_embed_class", False)))

    monkeypatch.setattr(timm, "create_model", fake)
    enc = E.build_virchow2(pretrained=False) if kind == "virchow2" else E.build_uni2h(pretrained=False)
    if kind == "virchow2":
        assert seen["name"] == E.VIRCHOW2 and seen["act_layer"] is torch.nn.SiLU
    else:
        assert seen["reg_tokens"] == E.UNI2H_REGISTERS and seen["no_embed_class"] and seen["patch_size"] == 14
    assert enc.registers == EXPECTED[kind]
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = enc(x)
        t = enc.model.forward_features(x)
    r = EXPECTED[kind]
    assert out["cls"].shape == (2, 192) and out["reg"].shape == (2, r, 192) and out["patch"].shape == (2, 196, 192)
    assert torch.equal(out["cls"], t[:, 0]) and torch.equal(out["reg"], t[:, 1:1 + r]) and torch.equal(out["patch"], t[:, 1 + r:])


def test_kaiko_has_no_registers():
    torch.manual_seed(0)
    enc = E.build_kaiko_vits16(pretrained=False).eval()
    assert enc.registers == EXPECTED["kaiko_vits16"]
    with torch.no_grad():
        out = enc(torch.randn(2, 3, 224, 224))
    assert out["cls"].shape == (2, 384) and out["reg"].shape == (2, 0, 384) and out["patch"].shape == (2, 196, 384)
