"""CAPI の隠し方の探索（6 手法 × 7 割合）で使う 2 つの隠し方 ``checkerboard``（市松）と ``beit``（BEiT 型の長方形で
ちょうどの枚数＋roll）の試験．

- 隠す枚数は全割合でちょうど round(256 × 割合)，``vis`` と ``hid`` は重ならず 256 か所をちょうど覆う，``vis`` は昇順．
- 位置ごとの隠れる確率が一様（4,000 枚）．
- 市松は 50% 以下で，隠したパッチの上下左右が隠れていない．
- 同じ種の rng で同じ結果（乱数は渡された rng だけから引く）．
- ほかの隠し方の出力が記録した値と一致する（種 1234 で測った値と比べる）．
- 市松に roll: true が来たら，設定の読み込み（schema）と check_masks で起動の前に止まる．
- 市松の 50% 超では，``hid`` の先頭 51 個（予測する位置）が両方の組から枚数の比のとおりに混ざる．
- BEiT の作り直しの割合（2,000 枚，種 0．作った回数が 2 以上の画像の割合）: 20% 0.000，27.5% 0.001，35% 0.001，42.5% 0.004，
  50% 0.010，57.5% 0.015，65% 0.044（最大 4 回）．1 枚 0.07〜0.18 ms．
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from pathssl.masking import MASKS, beit_mask_exact, check_masks, make_masks, mask_args
from pathssl.train.config import load_train_config

GRID = 16
RATIOS = (0.2, 0.275, 0.35, 0.425, 0.5, 0.575, 0.65)
NEW = (("checkerboard", {"roll": False}), ("beit", {"roll": True}))


def _masks(kind: str, extra: dict, r: float, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    out = make_masks(kind, {"mask_ratio": r, **extra}, np.random.default_rng(seed), n, GRID)
    return out["vis"].numpy(), out["hid"].numpy()


def test_registered_and_args_from_config():
    assert MASKS["checkerboard"].keys == ("vis", "hid") and MASKS["checkerboard"].args == ("mask_ratio", "roll")
    assert MASKS["beit"].keys == ("vis", "hid") and MASKS["beit"].args == ("mask_ratio", "roll")
    assert mask_args("beit", {"kind": "beit", "mask_ratio": "0.275", "roll": 1}) == {"mask_ratio": 0.275, "roll": True}
    check_masks("checkerboard", {"mask_ratio": 0.5}, ("vis", "hid"))
    with pytest.raises(ValueError, match="受け取らない"):
        mask_args("checkerboard", {"kind": "checkerboard", "mask_ratio": 0.5, "block_size": 2})
    with pytest.raises(ValueError, match="roll をかけない"):
        make_masks("checkerboard", {"mask_ratio": 0.5, "roll": True}, np.random.default_rng(0), 1, GRID)


@pytest.mark.parametrize("kind,extra", NEW)
@pytest.mark.parametrize("r", RATIOS)
def test_exact_count_and_cover(kind, extra, r):
    n = int(round(256 * r))
    vis, hid = _masks(kind, extra, r, 200)
    assert vis.shape == (200, 256 - n) and hid.shape == (200, n) and vis.dtype == np.int64 and hid.dtype == np.int64
    for v, h in zip(vis, hid):
        assert np.array_equal(np.sort(np.concatenate([v, h])), np.arange(256))
        assert np.all(np.diff(v) > 0)


@pytest.mark.parametrize("kind,extra", NEW)
@pytest.mark.parametrize("r", (0.2, 0.35, 0.5, 0.65))
def test_uniform_per_position(kind, extra, r):
    """4,000 枚で位置ごとの隠れる率は round(256 r) / 256 の ±0.035 の中（2 項分布の標準偏差は約 0.008）．"""
    _, hid = _masks(kind, extra, r, 4000, seed=1)
    m = np.zeros((4000, 256), dtype=bool)
    np.put_along_axis(m, hid, True, axis=1)
    p = int(round(256 * r)) / 256
    assert np.abs(m.mean(0) - p).max() < 0.035


def test_beit_without_roll_is_center_heavy():
    """roll なしでは長方形が格子の中に収まるので中央が隠れやすい（roll の効き目の確かめ）．"""
    _, hid = _masks("beit", {"roll": False}, 0.35, 2000)
    m = np.zeros((2000, 256), dtype=bool)
    np.put_along_axis(m, hid, True, axis=1)
    rate = m.mean(0).reshape(GRID, GRID)
    assert rate[7:9, 7:9].mean() > 0.5 and rate[[0, 0, 15, 15], [0, 15, 0, 15]].mean() < 0.15


@pytest.mark.parametrize("r", (0.2, 0.275, 0.35, 0.425, 0.5))
def test_checkerboard_neighbours_visible_up_to_half(r):
    _, hid = _masks("checkerboard", {"roll": False}, r, 500)
    for h in hid:
        m = np.zeros((GRID, GRID), dtype=bool)
        m.reshape(-1)[h] = True
        assert not (m[1:] & m[:-1]).any() and not (m[:, 1:] & m[:, :-1]).any()
        par = (h // GRID + h % GRID) % 2
        assert len(set(par.tolist())) == 1  # 1 つの組の中だけ


def test_checkerboard_over_half_fills_one_group_first():
    _, hid = _masks("checkerboard", {"roll": False}, 0.65, 300)
    par = (hid // GRID + hid % GRID) % 2
    counts = np.sort(np.stack([(par == 0).sum(1), (par == 1).sum(1)], 1), axis=1)
    assert np.all(counts[:, 1] == 128) and np.all(counts[:, 0] == 166 - 128)
    assert 0.4 < np.mean((par == 0).sum(1) == 128) < 0.6  # A と B を確率 1/2 で選ぶ


@pytest.mark.parametrize("kind,extra", NEW)
def test_same_seed_same_result(kind, extra):
    a = _masks(kind, extra, 0.425, 50, seed=7)
    b = _masks(kind, extra, 0.425, 50, seed=7)
    c = _masks(kind, extra, 0.425, 50, seed=8)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[1], c[1])


def test_hid_order_is_random():
    """隠す番号は無作為な順（``query.select: first`` で先頭をとると隠した中から無作為に選んだことになる）．"""
    for kind, extra in NEW:
        _, hid = _masks(kind, extra, 0.5, 100)
        assert np.mean([np.all(np.diff(h) > 0) for h in hid]) == 0


def test_beit_retry_rate_is_small():
    """作り直しの割合（作った回数が 2 以上の画像）は 65% でも 1 割未満（記録した値は頭の説明）．"""
    rng = np.random.default_rng(0)
    for r in RATIOS:
        n = int(round(256 * r))
        tries = np.array([beit_mask_exact(rng, GRID, n)[1] for _ in range(500)])
        assert np.mean(tries > 1) < 0.1


# 探索の設定（configs/train/sweep/）の mask の節．base.yaml の mask（inverse_capi，roll true）に重ねて読む
SWEEP_MASKS = {"CB": {"kind": "checkerboard", "mask_ratio": 0.275, "roll": False},
               "B1": {"kind": "random_squares", "mask_ratio": 0.2, "block_size": 1, "roll": True},
               "BE": {"kind": "beit", "mask_ratio": 0.575, "roll": True},
               "IV": {"kind": "inverse_capi", "mask_ratio": 0.425, "roll": True}}


@pytest.mark.parametrize("sym", sorted(SWEEP_MASKS))
def test_sweep_mask_sections_load_over_base(sym, tmp_path, monkeypatch):
    """CA-D-S12-50M-K1024-T0.03-R2-B4-M50 の mask の節を置き換えた設定が base.yaml に重ねて読め，隠し方の引数がその節のとおり．"""
    import yaml
    from pathlib import Path

    monkeypatch.setenv("PATHSSL_NO_LOCAL_CONFIG", "1")
    root = Path(__file__).resolve().parents[2] / "configs/train"
    cfg = yaml.safe_load((root / "sweep/ca-d-s12-50m-k1024-t0.03-r2-b4-m50.yaml").read_text(encoding="utf-8"))
    cfg["mask"] = SWEEP_MASKS[sym]
    p = tmp_path / "x.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    got = load_train_config([root / "base.yaml", p], base=root / "base.yaml")["mask"]
    want = dict(SWEEP_MASKS[sym])
    if sym == "IV":
        want.setdefault("aspect", got.get("aspect"))
    assert {k: v for k, v in got.items() if v is not None} == {k: v for k, v in want.items() if v is not None}
    out = make_masks(got["kind"], mask_args(got["kind"], got), np.random.default_rng(0), 4, GRID)
    assert out["hid"].shape[1] == (int(256 * want["mask_ratio"]) if sym == "IV" else int(round(256 * want["mask_ratio"])))


def test_checkerboard_roll_true_stops_before_training(tmp_path, monkeypatch):
    """市松に roll: true（base.yaml の roll: true を打ち消し忘れた設定）は，設定の読み込みと check_masks で止まる．"""
    import yaml
    from pathlib import Path

    from pathssl.train.schema import ConfigError

    with pytest.raises(ValueError, match="roll をかけない"):
        check_masks("checkerboard", {"mask_ratio": 0.5, "roll": True}, ("vis", "hid"))
    monkeypatch.setenv("PATHSSL_NO_LOCAL_CONFIG", "1")
    root = Path(__file__).resolve().parents[2] / "configs/train"
    cfg = yaml.safe_load((root / "sweep/ca-d-s12-50m-k1024-t0.03-r2-b4-m50.yaml").read_text(encoding="utf-8"))
    for mask in ({"kind": "checkerboard", "mask_ratio": 0.5}, {"kind": "checkerboard", "mask_ratio": 0.5, "roll": True}):
        cfg["mask"] = mask  # roll を書かなければ base.yaml の roll: true が重なる
        p = tmp_path / "x.yaml"
        p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        with pytest.raises(ConfigError, match="roll をかけない"):
            load_train_config([root / "base.yaml", p], base=root / "base.yaml")


def test_checkerboard_over_half_queries_mix_both_groups():
    """65%（166 枚 = 一方の組 128 ＋ もう一方 38）で，予測に使う hid の先頭 51 個のうち少ない方の組の数の平均は 51 × 38 / 166．"""
    _, hid = _masks("checkerboard", {"roll": False}, 0.65, 3000, seed=3)
    head = hid[:, :51]
    par = (head // GRID + head % GRID) % 2
    full_par = (hid // GRID + hid % GRID) % 2
    major = (np.sum(full_par == 0, 1) == 128).astype(int)  # 128 枚の組（0 なら A）
    minority = np.where(major[:, None] == 1, par == 1, par == 0).sum(1)
    want = 51 * 38 / 166
    assert abs(minority.mean() - want) < 0.3 and minority.min() >= 0 and (minority > 0).mean() > 0.99


# ほかの隠し方の出力の記録（種 1234，8 枚．返したキーの順に番号の配列の bytes を sha256 に入れた先頭 16 桁）
GOLDEN = [("ibot", {}, 14, "58b4a2443e24dc5f"), ("multiblock", {}, 14, "2a23e7f6ab02c0b3"),
          ("inverse", {"mask_ratio": 0.65}, 16, "47d21b08c4b088ab"), ("inverse_capi", {"mask_ratio": 0.65}, 16, "2484788ee84eb437"),
          ("random_squares", {"mask_ratio": 0.5, "block_size": 2}, 16, "4828fc5782f7bec6"),
          ("random_squares", {"mask_ratio": 0.35, "block_size": 4}, 16, "7de51c03e369d6e7"),
          ("random_squares", {"mask_ratio": 0.2, "block_size": 1}, 16, "95f477b7fa987b8d")]


@pytest.mark.parametrize("kind,args,grid,want", GOLDEN)
def test_existing_masks_unchanged(kind, args, grid, want):
    out = make_masks(kind, args, np.random.default_rng(1234), 8, grid)
    h = hashlib.sha256()
    for k in sorted(out):
        h.update(k.encode())
        h.update(out[k].numpy().tobytes())
    assert h.hexdigest()[:16] == want
