"""自己蒸留の損失，iBOT の隠し方，ヘッド，GPU（ここでは CPU）での拡張．"""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pathssl.ssl import DINOHead, dino_loss_per_image, ibot_loss_per_image, ibot_masks, kde_loss
from pathssl.train.augment import AugmentSpec, center_crop, multi_crop


def test_dino_loss_matches_reference_and_gradient():
    torch.manual_seed(0)
    s = torch.randn(10, 3, 40, dtype=torch.float64, requires_grad=True)
    t = torch.softmax(torch.randn(2, 3, 40, dtype=torch.float64), -1)
    got = dino_loss_per_image(s, t, 0.1)
    logp = F.log_softmax(s / 0.1, -1)
    ce = -torch.einsum("tbk,sbk->tsb", t, logp)
    keep = torch.ones(2, 10, dtype=torch.bool)
    keep[0, 0] = keep[1, 1] = False
    ref = ce[keep].sum(0) / 18
    assert torch.allclose(got.double(), ref, rtol=1e-5, atol=1e-5)
    g1, = torch.autograd.grad(got.sum(), s)
    g2, = torch.autograd.grad(ref.sum(), s)
    assert torch.allclose(g1, g2, rtol=1e-5, atol=1e-5)


def test_ibot_loss_averages_per_image():
    torch.manual_seed(0)
    x = torch.randn(6, 30, dtype=torch.float64, requires_grad=True)
    t = torch.softmax(torch.randn(6, 30, dtype=torch.float64), -1)
    idx = torch.tensor([0, 0, 2, 2, 2, 3])
    got = ibot_loss_per_image(x, t, idx, 5, 0.1)
    ce = -(t * F.log_softmax(x / 0.1, -1)).sum(-1)
    assert float(got[0]) == pytest.approx(float(ce[:2].mean()), rel=1e-5) and float(got[1]) == 0.0
    assert float(got[2]) == pytest.approx(float(ce[2:5].mean()), rel=1e-5)


def test_kde_loss_for_identical_features():
    z = torch.ones(8, 4)
    assert float(kde_loss(z, kappa=5.0)) == pytest.approx(5.0 + math.log(8), rel=1e-5)


def test_ibot_masks_ratio_and_probability():
    rng = np.random.default_rng(0)
    m = ibot_masks(rng, 2000, grid=14)
    frac = m.mean(1)
    masked = frac > 0
    assert 0.45 < masked.mean() < 0.55
    assert frac[masked].min() >= 0.05 and frac[masked].max() <= 0.55
    assert 0.25 < frac[masked].mean() < 0.35


def test_head_parameters_and_unit_norm_weights():
    h = DINOHead(384, 16384, 2048, 384)
    assert sum(p.numel() for p in h.parameters()) == 12_079_488  # 表 3 の「ヘッド 1 つ」（12.1M）
    assert not h.last_layer.weight_g.requires_grad


def test_multi_crop_shapes_and_center_crop():
    g = torch.Generator().manual_seed(0)
    img = torch.randint(0, 256, (2, 3, 392, 392), dtype=torch.uint8)
    glob, loc = multi_crop(img, AugmentSpec(), g)
    assert glob.shape == (4, 3, 224, 224) and loc.shape == (16, 3, 96, 96)
    assert torch.isfinite(glob).all() and torch.isfinite(loc).all()
    c = center_crop(img)
    assert c.shape == (2, 3, 224, 224)
