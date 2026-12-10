"""倍率による特徴の違いの指標と，親と子の組の作り方と取り出し（合成のデータとシャードで確かめる）．"""

import io
import tarfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from pathssl.eval.__main__ import _model_overrides, eval_dir, main
from pathssl.eval.features import extract, load_teacher
from pathssl.eval.metrics import knn_predict, knn_predict_cross
from pathssl.eval.pairs import NEIGHBORS, crop_offset, extract_pairs, grid_cells, make_pairs
from pathssl.eval.routing import adjusted_within_r2, within_r2
from pathssl.eval.scale import mag_r2, mag_sums, parent_neighbor_rows, scale_report
from pathssl.backbone import ViT, spec_from_dict
from pathssl.train.augment import center_crop
from pathssl.train.data import MAGCODES, build_shard_index, load_slide_table

TINY = {"preset": "D12", "width": 64, "depth": 2, "heads": 2}


# --------------------------------------------------------------------------- 指標（合成の特徴）


def _holdout(n_slides=400, n_tiles=8, d=32, n_cls=4, slide_sd=2.0, tile_sd=1.0, per_mag_slide=False, offset=0.0,
             rotate=False, seed=0):
    """がん種の中心＋スライドの雑音＋タイルの雑音の特徴．倍率ごとに，ずらす，回す，スライドの雑音を独立にする，を選べる．"""
    rng = np.random.default_rng(seed)
    y = np.arange(n_slides) % n_cls
    proto = rng.normal(size=(n_cls, d))
    proto /= np.linalg.norm(proto, axis=1, keepdims=True)
    base = proto[y] + slide_sd * rng.normal(size=(n_slides, d)) / np.sqrt(d)
    tiles = {}
    for m in MAGCODES:
        sl = base + (slide_sd * rng.normal(size=(n_slides, d)) / np.sqrt(d) if per_mag_slide else 0)
        if rotate:
            sl = sl @ np.linalg.qr(rng.normal(size=(d, d)))[0]
        s = np.repeat(np.arange(n_slides), n_tiles)
        f = sl[s] + offset * rng.normal(size=d) / np.sqrt(d) + tile_sd * rng.normal(size=(len(s), d)) / np.sqrt(d)
        tiles[m] = {"slide": s, "feat": {None: torch.tensor(f, dtype=torch.float16)}}
    return {"iters": [None], "slides": np.arange(n_slides), "tiles": tiles}, y


def _rows(rows, **cond):
    return [r for r in rows if all(r.get(k) == v for k, v in cond.items())]


def test_mag_r2_matches_routing_within_r2():
    # (スライド, 倍率) ごとの和から求めた値が，routing.within_r2(common=True) と adjusted_within_r2 に一致する
    rng = np.random.default_rng(0)
    n_s, d = 30, 5
    pos, feat, ys, strata, labels = [], [], [], [], []
    for mi in range(4):
        cnt = rng.integers(1, 6, n_s)
        p = np.repeat(np.arange(n_s), cnt)
        f = rng.normal(size=(len(p), d)) + mi * 0.3 + rng.normal(size=(n_s, d))[p]
        pos.append(p)
        feat.append(torch.from_numpy(f))
        ys.append(f)
        strata.append(p)
        labels.append(np.full(len(p), mi))
    y, s, lab = np.concatenate(ys), np.concatenate(strata), np.concatenate(labels)
    n, sm, q = mag_sums(pos, feat, n_s)
    r2, adj = mag_r2(n, sm, q)
    ref = within_r2(y, lab, s, common=True)
    assert r2 == pytest.approx(ref, rel=1e-7)
    assert adj == pytest.approx(adjusted_within_r2(ref, lab, s, common=True), rel=1e-7)
    # ブートストラップの重みは，スライドを写して別の層にしたものと同じ
    w = rng.integers(0, 3, n_s)
    rows = [(i, c) for i in range(n_s) for c in range(w[i])]
    yy, ss, ll = [], [], []
    for j, (i, _) in enumerate(rows):
        sel = s == i
        yy.append(y[sel])
        ss.append(np.full(sel.sum(), j))
        ll.append(lab[sel])
    yy, ss, ll = np.concatenate(yy), np.concatenate(ss), np.concatenate(ll)
    ref = within_r2(yy, ll, ss, common=True)
    r2w, adjw = mag_r2(n, sm, q, w)
    assert r2w == pytest.approx(ref, rel=1e-7)
    assert adjw == pytest.approx(adjusted_within_r2(ref, ll, ss, common=True), rel=1e-7)


def test_knn_cross_matches_knn_predict_on_the_same_set():
    torch.manual_seed(0)
    z = torch.randn(80, 8)
    y = torch.arange(80) % 3
    pt = torch.arange(80) // 2
    assert torch.equal(knn_predict(z, y, pt, k=5), knn_predict_cross(z, pt, z, y, pt, k=5))


def test_mag_shift_is_explained_and_no_shift_is_not():
    h, y = _holdout(offset=3.0)
    r = _rows(scale_report(h, None, y, np.arange(len(y)), n_boot=20), metric="mag_r2")[0]
    assert r["value"] > 0.7 and r["lo"] > 0.6
    h, y = _holdout()
    r = _rows(scale_report(h, None, y, np.arange(len(y)), n_boot=20), metric="mag_r2")[0]
    assert abs(r["value"]) < 0.01


def test_cross_retention():
    # 倍率で中身が変わらなければ保持率は 1 に近い
    h, y = _holdout()
    rows = scale_report(h, None, y, np.arange(len(y)), n_boot=20)
    ret = [r["value"] for r in _rows(rows, metric="cross_retention", centered=False)]
    assert len(ret) == 16 and np.mean(ret) == pytest.approx(1.0, abs=0.05)
    diag = _rows(rows, metric="cross_retention", centered=False, gallery="20x", query="20x")[0]
    assert diag["value"] == 1.0
    # 倍率ごとに別の向きに回すと，倍率をまたいでは当たらない
    h, y = _holdout(rotate=True)
    rows = scale_report(h, None, y, np.arange(len(y)), n_boot=20)
    off = [r["value"] for r in _rows(rows, metric="cross_retention", centered=False) if r["gallery"] != r["query"]]
    assert np.mean(off) < 0.5
    # 倍率ごとに大きくずらすと下がり，倍率ごとの平均を引くと戻る
    h, y = _holdout(offset=3.0)
    rows = scale_report(h, None, y, np.arange(len(y)), n_boot=20)
    raw = np.mean([r["value"] for r in _rows(rows, metric="cross_retention", centered=False)])
    cen = np.mean([r["value"] for r in _rows(rows, metric="cross_retention", centered=True)])
    assert cen == pytest.approx(1.0, abs=0.05) and raw < cen - 0.05


def test_combo_gain():
    # スライドの雑音が倍率ごとに独立なら，ほかの倍率を足す方が同じ倍率の残りを足すより当たる
    h, y = _holdout(per_mag_slide=True)
    rows = _rows(scale_report(h, None, y, np.arange(len(y)), n_boot=20), metric="combo_gain")
    assert len(rows) == 12 and np.mean([r["value"] for r in rows]) > 0.02
    assert all(r["n_slides"] == 400 for r in rows)
    # 倍率で中身が変わらなければ差はない
    h, y = _holdout()
    rows = _rows(scale_report(h, None, y, np.arange(len(y)), n_boot=20), metric="combo_gain")
    assert abs(np.mean([r["value"] for r in rows])) < 0.02


def test_parent_vs_neighbor():
    g = torch.Generator().manual_seed(0)
    n = 2000
    parent = torch.randn(n, 16, generator=g)
    near = parent + 0.3 * torch.randn(n, 16, generator=g)
    pairs = {"slide": np.arange(n) // 20, "child_mag": np.zeros(n, dtype=np.int64), "parent_mag": np.full(n, 2)}
    far = torch.randn(n, 16, generator=g)
    pr = {"pairs": pairs, "feat": {"cls": {"child": near, "parent": parent, "neighbor": far},
                                   "patch": {"child": torch.randn(n, 16, generator=g), "parent": parent,
                                             "neighbor": torch.randn(n, 16, generator=g)}}}
    rows = parent_neighbor_rows(pr, n_boot=50)
    cls = _rows(rows, kind="cls")[0]
    assert cls["value"] > 0.95 and cls["child"] == "40x" and cls["parent"] == "10x" and cls["n_slides"] == 100
    patch = _rows(rows, kind="patch")[0]
    assert patch["value"] == pytest.approx(0.5, abs=0.05) and patch["lo"] < 0.5 < patch["hi"]


# --------------------------------------------------------------------------- 組の作り方


def _index(cells: dict[int, list[tuple[int, int]]], side0: float):
    slide, x, y = [], [], []
    for s, cs in cells.items():
        for gx, gy in cs:
            slide.append(s)
            x.append(round(gx * side0))
            y.append(round(gy * side0))
    n = len(slide)
    return SimpleNamespace(slide=np.array(slide, dtype=np.int64), x=np.array(x, dtype=np.int64),
                           y=np.array(y, dtype=np.int64), side0=np.full(n, side0))


def _grid(a, b):
    return [(i, j) for i in range(a) for j in range(b)]


def _geometry():
    s0 = 388.8888888888889
    return {
        "m025": _index({0: _grid(8, 8), 1: _grid(8, 8)}, s0),
        "m050": _index({0: _grid(8, 8), 1: _grid(8, 8), 2: _grid(4, 4)}, 2 * s0),
        # スライド 1 の 10x は 1 マスだけ（隣がない）．スライド 2 には 40x がない
        "m100": _index({0: _grid(2, 2), 1: [(0, 0)], 2: _grid(2, 2)}, 4 * s0),
        "m200": _index({0: _grid(2, 2), 1: _grid(2, 2), 2: _grid(1, 1)}, 8 * s0),
    }


def test_make_pairs_parent_neighbor_and_crop():
    idx = _geometry()
    p = make_pairs(idx, n_per=64, seed=0)
    assert set(np.unique(p["slide"])) == {0, 1}  # 4 倍率がそろうスライドだけ
    for ci, pi in [(0, 2), (1, 3)]:
        sel = (p["child_mag"] == ci) & (p["parent_mag"] == pi)
        c, par = idx[MAGCODES[ci]], idx[MAGCODES[pi]]
        cx, cy = grid_cells(c)
        px, py = grid_cells(par)
        ch, pa, nb = p["child"][sel], p["parent"][sel], p["neighbor"][sel]
        assert np.array_equal(px[pa], cx[ch] // 4) and np.array_equal(py[pa], cy[ch] // 4)  # 子を含む親
        assert np.array_equal(c.slide[ch], par.slide[pa]) and np.array_equal(par.slide[nb], par.slide[pa])
        dx, dy = px[nb] - px[pa], py[nb] - py[pa]
        assert np.array_equal(dx, p["dx"][sel]) and np.array_equal(dy, p["dy"][sel])
        assert set(zip(dx.tolist(), dy.tolist())) <= set(NEIGHBORS)
        assert ((p["left"][sel] >= 0) & (p["left"][sel] <= 392 - 224)).all()
        assert ((p["top"][sel] >= 0) & (p["top"][sel] <= 392 - 224)).all()
    # 40x と 10x: スライド 0 は 64 枚とも組になる，スライド 1 は親に隣がないので組がない
    s = (p["child_mag"] == 0)
    assert (p["slide"][s] == 0).sum() == 64 and (p["slide"][s] == 1).sum() == 0
    assert ((p["child_mag"] == 1) & (p["slide"] == 1)).sum() == 64
    # 親の中の子の位置（0〜3 列）ごとに，子の中心に合わせて寄せた位置: 49, 147, 245, 343 の中心 → 0, 35, 133, 168
    c = idx["m025"]
    col = grid_cells(c)[0][p["child"][s]] % 4
    assert set(zip(col.tolist(), p["left"][s].tolist())) == {(0, 0), (1, 35), (2, 133), (3, 168)}
    # 数の上限と，種で決まること
    a = make_pairs(idx, n_per=10, seed=0)
    b = make_pairs(idx, n_per=10, seed=0)
    other = make_pairs(idx, n_per=10, seed=1)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert np.bincount(a["slide"][a["child_mag"] == 0]).max() == 10
    assert not np.array_equal(a["child"], other["child"])
    # 選ぶスライドを絞っても，残ったスライドの組は変わらない
    only = make_pairs(idx, slides=[0], n_per=10, seed=0)
    keep = a["slide"] == 0
    assert all(np.array_equal(only[k], a[k][keep]) for k in a)


def test_crop_offset_stays_inside():
    side = 388.0
    u = crop_offset(np.array([0, 3 * side]), np.full(2, side), np.zeros(2), np.full(2, 4 * side))
    assert u.tolist() == [0, 392 - 224]


# --------------------------------------------------------------------------- 取り出し（合成のシャード，小さな ViT，CPU）


def _jpeg(rng, size=392) -> bytes:
    img = Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).resize((size, size), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@pytest.fixture(scope="module")
def holdout_data(tmp_path_factory):
    """3 枚のホールドアウトのスライド（_geometry の配置）の合成のシャード．"""
    root = tmp_path_factory.mktemp("scale")
    sids = ["s0", "s1", "s2"]
    geo = _geometry()
    pd.DataFrame({
        "slide_id": sids, "patient_id": ["P0", "P1", "P2"], "project": ["TCGA-BRCA", "TCGA-KIRC", "TCGA-BRCA"],
        "institution": ["Inst A"] * 3, "primary_site": ["Breast", "Kidney", "Breast"], "scanscope_id": ["X"] * 3,
        "scan_date": ["01/02/10"] * 3, "split": ["holdout"] * 3, **{f"n_written_{m}": [1] * 3 for m in MAGCODES},
    }).to_parquet(root / "slides.parquet")
    (root / "analysis").mkdir()
    pd.DataFrame({"institution_raw": ["Inst A"], "institution": ["A"], "broker_bank_or_group": [False]}).to_csv(
        root / "analysis" / "institution_map_v1.csv", index=False)
    rng = np.random.default_rng(0)
    for m in MAGCODES:
        g = geo[m]
        (root / "shards" / "holdout" / m).mkdir(parents=True)
        (root / "tiles" / "holdout" / m).mkdir(parents=True)
        name = f"holdout-{m}-b000-0000.tar"
        rows = []
        with tarfile.open(root / "shards" / "holdout" / m / name, "w", format=tarfile.USTAR_FORMAT) as tf:
            for j in range(len(g.slide)):
                key = f"{sids[g.slide[j]]}_{m}_{j}"
                data = _jpeg(rng)
                info = tarfile.TarInfo(f"{key}.jpg")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
                rows.append({"key": key, "shard": name, "slide_id": sids[g.slide[j]], "jpeg_bytes": len(data),
                             "x": int(g.x[j]), "y": int(g.y[j]), "side0": float(g.side0[j])})
        pd.DataFrame(rows).to_parquet(root / "tiles" / "holdout" / m / "b000.parquet")
    pd.DataFrame({"patient_id": ["PX"], "institution": ["A"], "project": ["BRCA"], "n_slides": [1],
                  "slide_ids": ["sx"]}).to_csv(root / "reserved.csv", index=False)
    return root


def _indexes(root):
    t = load_slide_table(root)
    return t, {m: build_shard_index(root, "holdout", m, t, coords=True) for m in MAGCODES}


def test_shard_index_coords(holdout_data):
    t, idx = _indexes(holdout_data)
    plain = build_shard_index(holdout_data, "holdout", "m025", t)
    assert plain.x is None and plain.side0 is None
    tab = pd.read_parquet(holdout_data / "tiles" / "holdout" / "m025" / "b000.parquet")
    assert np.array_equal(idx["m025"].x, tab.x) and np.allclose(idx["m025"].side0, tab.side0)
    assert np.array_equal(idx["m025"].offset, plain.offset)


@pytest.mark.parametrize("readout", ["cls", "mean"])
def test_extract_pairs_matches_direct_crops(holdout_data, readout):
    from pathssl.train.data import TileReader, decode_jpeg

    _, idx = _indexes(holdout_data)
    torch.manual_seed(0)
    vit = ViT(spec_from_dict({**TINY, "readout": readout})).eval()
    pairs = make_pairs(idx, n_per=6, seed=0)
    res = extract_pairs(vit, idx, pairs, torch.device("cpu"), batch=5, workers=0)
    n = len(pairs["child"])
    assert n == 6 * 3  # スライド 0 の 2 組の倍率と，スライド 1 の 20x と 5x
    kinds = {"cls", "patch"} | ({"token"} if readout == "mean" else set())
    assert set(res["feat"]) == kinds and res["readout"] == readout
    assert all(res["feat"][k][r].shape == (n, 64) for k in kinds for r in ("child", "parent", "neighbor"))
    readers = {m: TileReader(i) for m, i in idx.items()}
    for i in (0, n - 1):
        cm, pm = MAGCODES[pairs["child_mag"][i]], MAGCODES[pairs["parent_mag"][i]]
        child = decode_jpeg(readers[cm].read(int(pairs["child"][i])))[:, 84:308, 84:308]  # 392 の中央の 224
        top, left = int(pairs["top"][i]), int(pairs["left"][i])
        nb = decode_jpeg(readers[pm].read(int(pairs["neighbor"][i])))[:, top:top + 224, left:left + 224]
        with torch.no_grad():
            o = vit(center_crop(torch.stack([child, nb])))
        assert torch.allclose(res["feat"]["cls"]["child"][i].float(), o["cls"][0], atol=1e-2)
        assert torch.allclose(res["feat"]["patch"]["neighbor"][i].float(), o["patch"][1].mean(0), atol=1e-2)
        if readout == "mean":
            assert torch.allclose(res["feat"]["token"]["child"][i].float(), o["cls_token"][0], atol=1e-2)
            assert torch.allclose(res["feat"]["cls"]["child"][i], res["feat"]["patch"]["child"][i], atol=1e-3)


def test_features_keep_old_keys_and_add_patch_mean(holdout_data):
    t, idx = _indexes(holdout_data)
    torch.manual_seed(0)
    vit = ViT(spec_from_dict(TINY)).eval()
    res = extract(vit, idx, np.arange(3), torch.device("cpu"), n_per=8, workers=0, routes=False)
    assert res["readout"] == "cls" and "mean_token" not in res
    for m in MAGCODES:
        tm = res["tiles"][m]
        assert set(tm) == {"slide", "row", "feat", "feat_patch"}
        assert tm["feat"][None].shape == tm["feat_patch"][None].shape
        mean, n = res["mean"][m][None]
        mean_p, n_p = res["mean_patch"][m][None]
        assert torch.equal(n, n_p) and mean.shape == mean_p.shape
        assert not torch.allclose(tm["feat"][None], tm["feat_patch"][None])
        assert np.array_equal(idx[m].slide[tm["row"]], tm["slide"])


def test_load_teacher_model_override(tmp_path):
    torch.manual_seed(0)
    vit = ViT(spec_from_dict(TINY))
    ck = tmp_path / "ckpt" / "teacher_000000001.pt"
    ck.parent.mkdir()
    state = {f"backbone.{k}": v for k, v in vit.state_dict().items()}
    torch.save({"config": {"version": 2, "ssl": {"method": "dino"}, "model": dict(TINY)}, "teacher": state}, ck)
    a, _ = load_teacher(ck, torch.device("cpu"))
    b, cfg = load_teacher(ck, torch.device("cpu"), model={"readout": "mean"})
    assert a.spec.readout == "cls" and b.spec.readout == "mean" and cfg["model"]["readout"] == "mean"
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        oa, ob = a(x), b(x)
    assert torch.allclose(ob["cls"], oa["patch"].mean(1), atol=1e-5) and torch.allclose(ob["cls_token"], oa["cls"])
    ov = _model_overrides(["model.readout=mean", "paths.runs=/x", "model.moe.top_k=2"])
    assert ov == {"readout": "mean", "moe": {"top_k": 2}}
    assert eval_dir(ck) == tmp_path / "eval" / "teacher_000000001"
    assert eval_dir(ck, {"readout": "mean"}).name == "teacher_000000001_readout-mean"
    # bench: 学習した重みにも項目の model が効く
    from pathssl.bench.encoders import build_backbone
    from pathssl.bench.eva import build

    m, kind = build_backbone({"name": "x", "ckpt": str(ck), "model": {"readout": "mean"}}, torch.device("cpu"))
    assert kind == "vit" and m.spec.readout == "mean"
    assert build(ckpt=str(ck), readout="mean").vit.spec.readout == "mean"
    assert build(ckpt=str(ck), readout="null").vit.spec.readout == "cls"


@pytest.mark.eval_golden
def test_commands_end_to_end(holdout_data, tmp_path):
    base = tmp_path / "base.yaml"
    paths = {"data_root": str(holdout_data), "reserved": str(holdout_data / "reserved.csv"), "runs": str(tmp_path),
             "probe": None}
    base.write_text(yaml.safe_dump({"version": 2, "paths": paths}))
    out = tmp_path / "out"
    model = [f"--override=model.{k}={v}" for k, v in TINY.items() if k != "preset"]
    common = ["--untrained", "D12", "--config", str(base), *model, "--out-dir", str(out), "--workers", "0",
              "--device", "cpu"]
    assert main(["features", "--set", "holdout", "--tiles", "8", *common]) == 0
    assert main(["scale-pairs", "--pairs", "4", "--batch", "4", *common]) == 0
    pr = torch.load(out / "scale_pairs.pt", weights_only=False)
    assert len(pr["pairs"]["child"]) == 12 and pr["feat"]["cls"]["child"].shape == (12, 64)
    assert main(["scale", "--dir", str(out), "--config", str(base), "--boot", "5",
                 "--out", str(tmp_path / "all.csv")]) == 0
    t = pd.read_csv(out / "scale.csv")
    assert {"mag_r2", "cross_knn", "cross_retention", "parent_vs_neighbor"} <= set(t.metric)
    assert set(t.kind) == {"cls", "patch"}
    assert (tmp_path / "all.csv").is_file() and (tmp_path / "all.json").is_file()

    # 評価の回帰の基準: 特徴，組の特徴，倍率の指標の表とまとめ
    from tests.support import eval_golden as EG

    root = [(str(tmp_path), "<root>"), (tmp_path.parent.name, "<run>")]  # モデルの名前は実行の場所の名前
    rec = EG.tree_digest(out, root)
    rec["all.csv"] = EG.file_digest(tmp_path / "all.csv", root)
    rec["all.json"] = EG.file_digest(tmp_path / "all.json", root)
    EG.check("eval_commands", rec)


@pytest.mark.eval_golden
def test_report_end_to_end(holdout_data, tmp_path):
    """特徴（MoE の小さい ViT．振り分けも記録する）から report（特徴の指標とルーティングの解析）までを評価の基準と比べる．"""
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump({"version": 2, "paths": {"data_root": str(holdout_data), "reserved": str(holdout_data / "reserved.csv"),
                                              "runs": str(tmp_path), "probe": None}}))
    out = tmp_path / "out"
    model = [f"--override=model.{k}={v}" for k, v in TINY.items() if k != "preset"]
    model += ["--override=model.moe_blocks=[1]", "--override=model.moe.expert_hidden=32",
              "--override=model.moe.shared_hidden=32"]
    assert main(["features", "--set", "holdout", "--tiles", "8", "--untrained", "M12", "--config", str(base), *model,
                 "--out-dir", str(out), "--workers", "0", "--device", "cpu"]) == 0
    assert main(["report", "--dir", str(out), "--config", str(base), "--perm", "5"]) == 0
    assert (out / "report.csv").is_file()
    from tests.support import eval_golden as EG

    root = [(str(tmp_path), "<root>"), (tmp_path.parent.name, "<run>")]
    EG.check("eval_report", EG.tree_digest(out, root))


@pytest.mark.parametrize("encoder", ["virchow2", "kaiko_vits16"])
def test_features_of_external_encoders(holdout_data, tmp_path, monkeypatch, encoder):
    """``features --encoder``: 外のモデル（重みの代わりに同じ register の数の小さい timm の ViT）のタイルの特徴が，
    同じタイルの中央の 224 を直に通した CLS とパッチの平均に一致し，形は学習したモデルの特徴と同じ（report が読める）．"""
    import timm

    import pathssl.eval.encoders as E
    from pathssl.train.data import TileReader, decode_jpeg

    real = timm.create_model

    def tiny(name, pretrained=False, **kw):
        torch.manual_seed(0)
        return real("vit_tiny_patch16_224", pretrained=False, num_classes=0, depth=1,
                    reg_tokens=E.VIRCHOW2_REGISTERS if encoder == "virchow2" else 0)

    monkeypatch.setattr(timm, "create_model", tiny)
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump({"version": 2, "paths": {"data_root": str(holdout_data), "reserved": str(holdout_data / "reserved.csv"),
                                              "runs": str(tmp_path), "probe": None}}))
    out = tmp_path / "out"
    extra = ["--weights", str(tmp_path / "none.pth")] if encoder == "kaiko_vits16" else []
    if encoder == "kaiko_vits16":
        seen = []

        def kaiko(weights=None, pretrained=True):
            seen.append((weights, pretrained))
            return tiny("x")

        monkeypatch.setattr(E, "kaiko_vits16_model", kaiko)
    assert main(["features", "--set", "holdout", "--tiles", "8", "--encoder", encoder, *extra, "--config", str(base),
                 "--out-dir", str(out), "--workers", "0", "--batch", "5", "--device", "cpu"]) == 0
    if encoder == "kaiko_vits16":
        assert seen == [(str(tmp_path / "none.pth"), True)]  # --weights が重みを読む所に届く
    res = torch.load(out / "holdout.pt", weights_only=False)
    assert res["readout"] == "cls" and res["iters"] == [None] and set(res) >= {"mean", "mean_patch"}
    assert "mean_token" not in res and all(r == {} for r in res["routes"].values())
    enc = E.build_virchow2(pretrained=False) if encoder == "virchow2" else E.build_kaiko_vits16(pretrained=False)
    enc.eval()
    _, idx = _indexes(holdout_data)
    for m in MAGCODES:
        tm = res["tiles"][m]
        assert set(tm) == {"slide", "row", "feat", "feat_patch"} and tm["feat"][None].shape[1] == 192
        reader = TileReader(idx[m])
        x = center_crop(torch.stack([decode_jpeg(reader.read(int(r))) for r in tm["row"][:3]]))
        with torch.no_grad():
            o = enc(x)
        assert torch.allclose(tm["feat"][None][:3].float(), o["cls"], atol=1e-2)
        assert torch.allclose(tm["feat_patch"][None][:3].float(), o["patch"].mean(1), atol=1e-2)
    assert main(["report", "--dir", str(out), "--config", str(base), "--perm", "5"]) == 0


def test_external_encoders_have_no_iterations_or_routes():
    import pathssl.eval.encoders as E

    enc = E.build_kaiko_vits16(pretrained=False)
    with pytest.raises(ValueError, match="反復"):
        extract(enc, {}, [], torch.device("cpu"), iters=(2,), kind="kaiko_vits16")
    with pytest.raises(ValueError, match="kind"):
        extract(enc, {}, [], torch.device("cpu"), kind="timm")
