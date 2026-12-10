"""ヘッド，エンコーダ，eva に渡す関数，ルーティングの解析．"""

import numpy as np
import pytest
import torch

from pathssl.bench import routing as R
from pathssl.bench.abmil import ABMIL, AbmilSettings, train_abmil
from pathssl.bench.counting import CountHead, CountSettings, train_count_head
from pathssl.bench.encoders import Encoder, TimmTokens, make_tags
from pathssl.bench.eva import build
from pathssl.bench.extract import load_features, save_features
from pathssl.backbone import ViT, build_vit, spec_from_dict

TINY = {"preset": "D12", "width": 64, "depth": 2, "heads": 2, "img_size": 64}
TINY_R = {"preset": "R18", "width": 64, "depth": 3, "heads": 2, "img_size": 64,
          "recurrent": {"prelude": 1, "core": 1, "coda": 1}}


def test_abmil_output_does_not_depend_on_tile_order():
    torch.manual_seed(0)
    m = ABMIL(16, 3).eval()
    x = torch.randn(2, 10, 16)
    a, wa = m(x)
    perm = torch.randperm(10)
    b, wb = m(x[:, perm])
    assert torch.allclose(a, b, atol=1e-6) and torch.allclose(wa[:, perm], wb, atol=1e-6)


def test_abmil_training_is_reproducible_and_learns():
    g = torch.Generator().manual_seed(0)
    y = torch.arange(60) % 3
    x = torch.randn(60, 8, 12, generator=g) + torch.nn.functional.one_hot(y, 12)[:, None].float() * 2
    st = AbmilSettings(max_epochs=15, patience=5)
    r1 = train_abmil(x[:40], y[:40], x[40:50], y[40:50], x[50:], 3, seed=1, settings=st)
    r2 = train_abmil(x[:40], y[:40], x[40:50], y[40:50], x[50:], 3, seed=1, settings=st)
    assert np.allclose(r1.probs, r2.probs) and r1.best_epoch == r2.best_epoch
    assert (r1.probs.argmax(1) == y[50:].numpy()).mean() > 0.6


def test_count_head_output_is_the_sum_of_the_density_map():
    torch.manual_seed(0)
    h = CountHead(32, 4)
    t = torch.randn(3, 196, 32)
    d = h.density(t)
    assert d.shape == (3, 4, 14, 14) and (d >= 0).all()
    assert torch.allclose(h(t), d.sum(dim=(2, 3)))
    assert h(torch.randn(2, 256, 32)).shape == (2, 4)  # 16×16 の格子にも同じヘッドを使える


def test_count_head_training_is_reproducible():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(80, 16, 8, generator=g)
    y = (x[:, :, :2].clamp_min(0).sum(1) * 2).round()
    st = CountSettings(epochs=4, batch=16)
    a = train_count_head(x[:50], y[:50], x[50:65], y[50:65], x[65:], seed=0, settings=st)
    b = train_count_head(x[:50], y[:50], x[50:65], y[50:65], x[65:], seed=0, settings=st)
    assert np.allclose(a.pred, b.pred) and a.best_epoch == b.best_epoch
    assert a.history[-1]["lr"] == pytest.approx(0.0, abs=1e-12)  # コサインで 0 まで下げる


def test_count_head_does_not_collapse_to_zero():
    # 数が数十あると，既定の初期値（最初の予測が約 136）からは絶対誤差の損失ですべて 0 に潰れていた
    g = torch.Generator().manual_seed(0)
    x = torch.randn(300, 196, 16, generator=g)
    y = torch.stack([x[:, :, 0].gt(0).sum(1) / 4, x[:, :, 1].gt(1).sum(1) / 2], 1).float()
    r = train_count_head(x[:200], y[:200], x[200:250], y[200:250], x[250:], seed=0, settings=CountSettings(epochs=10, batch=32))
    mean = y[:200].mean(0).numpy()
    assert np.all(np.abs(r.pred.mean(0) - mean) < 0.2 * mean)  # 0 に潰れず，平均の付近を答える
    assert min(h["val_main"] for h in r.history) < 1.1


def test_eva_backbone_returns_float32_cls_without_renormalizing(tmp_path):
    m = build(preset="D12")
    x = torch.randn(3, 3, 224, 224)
    out = m(x)
    assert out.dtype == torch.float32 and out.shape == (3, 384)
    torch.manual_seed(0)
    ref = ViT(spec_from_dict({"preset": "D12"})).eval()
    with torch.no_grad():
        assert torch.allclose(out, ref(x)["cls"], atol=1e-5)  # 入力をそのまま通す
    assert m.training is False and not m.train().training


def test_eva_random_model_uses_call_count_as_seed():
    a, b = build(preset="R18", iters="2"), build(preset="R18", iters="2")
    x = torch.randn(2, 3, 224, 224)
    f1, f2 = a(x), a(x)
    assert torch.allclose(b(x), f1) and torch.allclose(b(x), f2)  # 同じ回数目なら同じ
    assert not torch.allclose(f1, f2)  # 回数が違えば初期状態が違う
    assert build(preset="R18", iters="null").iters is None


def test_random_encoder_features_match_for_the_same_seed():
    torch.manual_seed(0)
    vit = build_vit(spec_from_dict(TINY_R)).eval()
    enc = Encoder("R", vit, "vit", make_tags({"name": "R", "iters": [2], "seed_offsets": [0, 1000000]}, True))
    assert [t.name for t in enc.tags] == ["R_r2", "R_r2_s1000000"]
    x = torch.randn(2, 3, 64, 64)
    a, b = enc(x, enc.tags[0], 5)["cls"], enc(x, enc.tags[0], 5)["cls"]
    assert torch.equal(a, b)
    assert not torch.allclose(a, enc(x, enc.tags[1], 5)["cls"])
    assert vit.state_generator is None


def test_virchow2_token_split():
    import timm

    m = timm.create_model("vit_tiny_patch16_224", pretrained=False, reg_tokens=4, num_classes=0)
    v = TimmTokens(m, 4).eval()
    x = torch.randn(2, 3, 224, 224)
    out = v(x)
    with torch.no_grad():
        t = m.forward_features(x)
    assert out["patch"].shape == (2, 196, m.embed_dim) and out["reg"].shape == (2, 4, m.embed_dim)
    assert torch.equal(out["cls"], t[:, 0]) and torch.equal(out["patch"], t[:, 5:])


def test_features_round_trip(tmp_path):
    f = torch.randn(3, 4, 8)
    save_features(tmp_path / "t" / "tiles20.pt", ["a", "b", "c"], f, {"batch": 2})
    ids, g, meta = load_features(tmp_path / "t" / "tiles20.pt")
    assert ids == ["a", "b", "c"] and torch.equal(g, f.half()) and meta == {"batch": 2}


def test_token_labels():
    # 左上 (100, 200) の領域．トークン (0, 0) を覆う正方形と，トークン (1, 2) の 3 分の 1 だけを覆う正方形
    sq = np.array([[100, 200], [115, 200], [115, 215], [100, 215]])
    small = np.array([[132, 216], [136, 216], [136, 231], [132, 231]])
    lab = R.token_labels([sq, small], [2, 1], 100, 200, n_types=5)
    assert lab[0] == 2 and lab[1 * 14 + 2] == 5 and (lab[1:] == 5).sum() == 195


def test_token_type_stats_detects_dependence():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 3, size=4000)
    region = np.repeat(np.arange(40), 100)
    topi = np.stack([labels * 2, labels * 2 + 1, rng.integers(6, 8, 4000)], 1)
    strata = rng.integers(0, 4, 4000)
    st = R.token_type_stats(topi, labels, region, strata, n_types=2, n_experts=8, n_perm=20)
    assert st["nmi_all"] > st["nmi_all_chance"] + 0.2 and st["nmi_all_p"] == pytest.approx(1 / 21)
    noise = R.token_type_stats(rng.integers(0, 8, (4000, 3)), labels, region, strata, 2, 8, n_perm=20)
    assert noise["nmi_all"] < 0.01
