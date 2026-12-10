"""teacher と student に独立にかける写真の揺らぎ（ca.indep_aug と ijepa.indep_aug，pathssl.train.augment.PhotoSpec）の試験．"""

import pytest
import torch

from pathssl.backbone import CAPI_LAYOUT
from tests.support.trainers import capi_method_stub, patch_jepa
from pathssl.train.augment import (MEAN, STD, AugmentSpec, PhotoSpec, crop_views, hed_jitter, jpeg_like, photometric,
                                  single_view)


def _img(b=4, size=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (b, 3, size, size), dtype=torch.uint8, generator=g)


def _gen(seed=1):
    return torch.Generator().manual_seed(seed)


def test_default_unchanged():
    """photo を与えなければ今までと同じ（color 偽なら 2 枚が同じ，乱数の消費も同じ）．"""
    spec = AugmentSpec(global_size=112)
    img = _img()
    a, b = single_view(img.clone(), spec, _gen())
    c, d = single_view(img.clone(), spec, _gen(), color=False)
    c2 = crop_views(img.float().div(255), 112, spec, _gen())
    m, s = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)
    assert torch.equal(c, d)
    assert torch.allclose(c, (c2 - m) / s)
    assert not torch.equal(a, b)  # color 真は今までどおり context の側だけ色を変える


def _smooth_img(b=4, size=128, seed=0):
    """滑らかな画像（白色雑音はぼかしと JPEG で相関が崩れるので，形の対応を見る試験に使わない）．"""
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(b, 3, size // 8, size // 8, generator=g)
    x = torch.nn.functional.interpolate(base, size=size, mode="bicubic", align_corners=False).clamp(0, 1)
    return (x * 255).round().to(torch.uint8)


def test_independent_views_same_geometry():
    spec = AugmentSpec(global_size=112)
    img = _smooth_img()
    t, s = single_view(img, spec, _gen(), color=False, photo=PhotoSpec())
    assert t.shape == s.shape == (4, 3, 112, 112)
    assert not torch.allclose(t, s)
    clean, _ = single_view(img, spec, _gen(), color=False)
    # 幾何は同じなので，揺らぎをかけない画像との相関は高い
    for x in (t, s):
        r = torch.corrcoef(torch.stack([x.flatten(), clean.flatten()]))[0, 1]
        assert r > 0.8


def test_deterministic():
    spec = AugmentSpec(global_size=112)
    img = _img()
    a = single_view(img, spec, _gen(5), color=False, photo=PhotoSpec())
    b = single_view(img, spec, _gen(5), color=False, photo=PhotoSpec())
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_color_and_photo_exclusive():
    with pytest.raises(ValueError):
        single_view(_img(), AugmentSpec(global_size=112), _gen(), color=True, photo=PhotoSpec())


def test_hed_jitter():
    x = _img().float().div(255)
    assert torch.equal(hed_jitter(x, 0.0, _gen()), x)
    y = hed_jitter(x, 0.05, _gen())
    assert y.shape == x.shape and float(y.min()) >= 0 and float(y.max()) <= 1
    assert 0 < float((y - x).abs().mean()) < 0.1


def test_jpeg_like_quality():
    # 滑らかな画像（JPEG の想定する自然な画像に近い）で，品質が高いほど元に近い
    g = _gen()
    base = torch.rand(4, 3, 14, 14, generator=g)
    x = torch.nn.functional.interpolate(base, size=112, mode="bicubic", align_corners=False).clamp(0, 1)
    e = {q: float((jpeg_like(x, torch.full((4,), float(q))) - x).abs().mean()) for q in (20, 60, 95, 100)}
    assert e[100] < 0.01  # 色差の間引きの分だけ残る（PIL の品質 100 で 0.0086，この近似で 0.0082）
    assert e[95] < e[60] < e[20]
    gray = x[:, :1].expand(-1, 3, -1, -1).contiguous()  # 色差がなければ品質 100 でほぼ元のまま
    assert float((jpeg_like(gray, torch.full((4,), 100.0)) - gray).abs().mean()) < 0.002
    with pytest.raises(ValueError):
        jpeg_like(torch.rand(1, 3, 100, 100), torch.tensor([90.0]))


def test_photometric_off_is_identity():
    x = _img().float().div(255)
    off = PhotoSpec(hed_sigma=0.0, jitter_p=0.0, blur_p=0.0, jpeg_p=0.0)
    assert torch.allclose(photometric(x, off, _gen()), x)


def test_all_off_equals_plain_view():
    """揺らぎを全部切った PhotoSpec では，目標の側も student の側も揺らぎなしの画像と同じ．"""
    spec = AugmentSpec(global_size=112)
    img = _smooth_img()
    off = PhotoSpec(hed_sigma=0.0, jitter_p=0.0, blur_p=0.0, jpeg_p=0.0)
    t, s = single_view(img, spec, _gen(3), color=False, photo=off)
    plain, _ = single_view(img, spec, _gen(3), color=False)
    # 揺らぎの判定で乱数を引くので，クロップの乱数の後の消費は違うが，クロップは同じ
    assert torch.allclose(t, plain, atol=1e-6) and torch.allclose(s, plain, atol=1e-6)


def test_base_config_default_off():
    from pathssl.train.schema import section_defaults

    assert section_defaults("ca")["indep_aug"] is None and section_defaults("ijepa")["indep_aug"] is None


def test_capi_step_teacher_sees_perturbed_image(monkeypatch):
    """capi の 1 ステップで target encoder は 1 枚目を受け取り，indep_aug があれば揺らいだ画像，なければ揺らぎなしの画像になる．"""

    import pathssl.train.jepa as J
    from pathssl.backbone import ViTSpec

    class Stop(Exception):
        pass

    seen = []

    class Rec:
        def set_route_recording(self, *a, **k):
            pass

        def __call__(self, x):
            seen.append(x.clone())
            return {"patch": torch.zeros(x.shape[0], 196, 4)}

    def stop(*a, **k):
        raise Stop

    patch_jepa(monkeypatch, "position_groups", stop)
    img = _smooth_img(2, 128)
    batch = {"img": img, "vis": torch.zeros(2, 69, dtype=torch.long), "hid": torch.zeros(2, 127, dtype=torch.long)}
    spec = AugmentSpec(global_size=112)
    outs = {}
    for name, photo in (("off", None), ("on", PhotoSpec())):
        m = capi_method_stub(seed=0, rank=0, world=1, aug=spec, teacher_backbone=Rec(), photo=photo,
                             cfg={"ca": {"color_context": False, "sk_groups": 7}, "query": {"ratio": 0.05}},
                             spec=ViTSpec(registers=16, **CAPI_LAYOUT, readout="mean"))
        with pytest.raises(Stop):
            m.steps([batch], 3, False, [])
        outs[name] = seen[-1]
    gen = torch.Generator().manual_seed(J._seed(0, 0, 3, 3))
    plain, _ = single_view(img, spec, gen, color=False)
    gen = torch.Generator().manual_seed(J._seed(0, 0, 3, 3))
    pert, _ = single_view(img, spec, gen, color=False, photo=PhotoSpec())
    assert torch.allclose(outs["off"], plain)
    assert torch.allclose(outs["on"], pert) and not torch.allclose(outs["on"], plain)


def test_hed_scale_multiplies_h_and_e_only():
    """hed_scale はヘマトキシリンとエオジンの濃度だけを [1−s, 1+s] 倍し，DAB の濃度は変えない．s 0 なら元のまま．"""
    import torch.nn.functional as F
    from pathssl.train.augment import _HED, hed_scale
    g = torch.Generator().manual_seed(0)
    x = torch.rand(16, 3, 16, 16, generator=g) * 0.8 + 0.1
    assert torch.equal(hed_scale(x, 0.0, g), x)
    y = hed_scale(x, 0.15, g)
    m = F.normalize(torch.tensor(_HED, dtype=torch.float32), dim=1)
    inv = torch.linalg.inv(m)
    cx = torch.einsum("brhw,rs->bshw", -torch.log(x), inv)
    cy = torch.einsum("brhw,rs->bshw", -torch.log(y.clamp_min(1e-6)), inv)
    # 端で切られない画素だけで比べる
    ok = ((y > 1e-3) & (y < 1 - 1e-3)).all(1, keepdim=True).expand_as(cx)
    ratio = (cy / cx)[:, :2][ok[:, :2] & (cx[:, :2].abs() > 0.05)]
    assert ratio.min() >= 0.85 - 1e-3 and ratio.max() <= 1.15 + 1e-3
    assert torch.allclose(cy[:, 2][ok[:, 2]], cx[:, 2][ok[:, 2]], atol=1e-3)
    # 画像ごとに独立に引く
    r = (cy[:, 0] / cx[:, 0]).flatten(1).median(1).values
    assert r.std() > 0.01
