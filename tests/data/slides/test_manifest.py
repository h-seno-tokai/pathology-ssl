"""manifest の通し試験．GDC・IDC・SVS ヘッダを作り物に差し替え，マスクは小さな PNG で用意する（通信なし）．"""

import gzip
import json

import pandas as pd
import pytest

from pathssl.data.core.config import DEFAULT_CONFIG, Workspace, load_config
from pathssl.data.slides import manifest
from tests.data.support.manifest_world import META, PAD, World, barcode, make_ws


@pytest.fixture()
def world(tmp_path):
    return World(tmp_path)


def reason_of(df, bc):
    return df.set_index("slide_barcode").loc[bc, "exclude_reason"]


def test_build_manifest_end_to_end(world, capsys):
    ws = make_ws(world)
    src, calls = world.sources()
    df = manifest.build_manifest(ws, sources=src)

    assert list(df.columns) == list(manifest.SLIDE_COLUMNS)
    assert len(df) == len(world.slides) == 58 and df["slide_id"].is_unique
    assert pd.read_parquet(ws.slides_parquet).shape == df.shape
    for col, dtype in manifest.SLIDE_COLUMNS.items():
        if dtype in ("Int64", "boolean", "float64", "bool", "int64"):
            assert str(df[col].dtype).lower() == dtype.lower(), col

    # 除外理由
    assert reason_of(df, barcode("AA", 1)) == "no_mpp"
    assert reason_of(df, barcode("AA", 2)) == "header_failed"
    assert reason_of(df, barcode("AA", 3)) == "no_mask"
    assert reason_of(df, barcode("AA", 4)) == "mask_mismatch"
    assert reason_of(df, barcode("AA", 5)) == "dims_mismatch"
    assert reason_of(df, barcode("AA", 6)) == "idc_ambiguous"
    assert reason_of(df, barcode("BB", 0)) == "no_mask"  # マスクは後から届く
    for bc in (barcode("AA", 7), barcode("AA", 8), META, barcode("AA", 9), barcode("AA", 10), barcode("AA", 12), barcode("AA", 30), barcode("AA", 30, 2)):
        assert reason_of(df, bc) == "", bc  # 転移（06）も除外しない
    assert reason_of(df, barcode("AA", 20)) == reason_of(df, barcode("AA", 20, 2)) == "mask_ambiguous"  # 大きさの合うマスクが複数ある
    counts = df["exclude_reason"].value_counts().to_dict()
    assert counts.get("no_mpp") == 1 and counts.get("header_failed") == 1 and counts.get("idc_ambiguous") == 1
    assert counts.get("no_mask") == 2 and counts.get("mask_ambiguous") == 2

    r = df.set_index("slide_barcode")
    # 取得元と取得量（サムネイルは数えない）
    assert r.loc[barcode("AA", 9), "source"] == "idc" and r.loc[barcode("AA", 9), "download_bytes"] == 800
    assert r.loc[barcode("AA", 7), "source"] == "gdc" and r.loc[barcode("AA", 7), "download_bytes"] == 1_000_000
    assert r.loc[barcode("AA", 7), "idc_status"] == "absent" and pd.isna(r.loc[barcode("AA", 7), "idc_series_uid"])
    assert r.loc[barcode("AA", 6), "idc_status"] == "ambiguous" and r.loc[barcode("AA", 6), "idc_n_candidates"] == 2
    assert r.loc[barcode("AA", 6), "source"] == "" and pd.isna(r.loc[barcode("AA", 6), "download_bytes"])
    # マスク
    assert r.loc[barcode("AA", 9), "mask_status"] == "ok" and r.loc[barcode("AA", 9), "mask_match"] == "exact"
    assert r.loc[barcode("AA", 8), "mask_match"] == "barcode"
    assert r.loc[barcode("AA", 10), "mask_match"] == "patient" and r.loc[barcode("AA", 10), "mask_file"].endswith("TCGA-AA-0010.svs_mask.png")
    assert r.loc[barcode("AA", 12), "mask_mpp"] == 1.0 and r.loc[barcode("AA", 9), "mask_mpp"] == 1.5
    assert r.loc[barcode("AA", 20), "mask_status"] == "ambiguous" and pd.isna(r.loc[barcode("AA", 20), "mask_file"])
    # 枝番の順ではなく大きさで割り当てる
    assert r.loc[barcode("AA", 30), "mask_file"].endswith("TCGA-AA-0030 (1).svs_mask.png")
    assert r.loc[barcode("AA", 30, 2), "mask_file"].endswith("TCGA-AA-0030.svs_mask.png")
    assert r.loc[barcode("AA", 3), "mask_status"] == "missing" and pd.isna(r.loc[barcode("AA", 3), "mask_file"])
    assert r.loc[barcode("AA", 4), "mask_status"] == "size_mismatch"
    assert r.loc[barcode("AA", 9), "mask_width"] == 1000 + PAD[0]
    # 施設・組織型・サンプル種別
    assert r.loc[barcode("AA", 9), "institution"] == "Some Hospital" and r.loc[barcode("AA", 9), "institution_source"] == "gdc"
    assert r.loc[META, "institution"] == "Table Hospital B" and r.loc[META, "institution_source"] == "tss_table"
    assert (r["histology"] == "Adenocarcinoma, NOS").all()
    assert r.loc[META, "sample_type_code"] == "06" and r.loc[META, "sample_type"] == "Metastatic"
    assert r.loc[barcode("AA", 9), "age_at_diagnosis_days"] == 20000

    # 分割: 患者単位．AA は 40 人の 10% = 4 人，BB は 12 人で最低 10 人
    per_patient = df.groupby("patient_id")["split"].nunique()
    assert (per_patient == 1).all()
    pat = df.drop_duplicates("patient_id")
    assert (pat[pat["project"] == "TCGA-AA"]["split"] == "holdout").sum() == 10  # 40 人の 10% = 4 だが最低 10 人
    assert (pat[pat["project"] == "TCGA-BB"]["split"] == "holdout").sum() == 10
    assert set(df["split"]) == {"holdout", "pretrain"}

    # 出力
    meta = ws.meta
    assert (meta / "idc_instances.parquet").exists() and (meta / "summary.txt").exists() and (meta / "gdc_query.json.gz").exists()
    inst = pd.read_parquet(meta / "idc_instances.parquet")
    assert set(inst["slide_id"]) == set(df.loc[df["source"] == "idc", "slide_id"]) - set(df.loc[df["idc_status"] == "ambiguous", "slide_id"])
    one = inst[inst["slide_id"] == r.loc[barcode("AA", 9), "slide_id"]]
    assert list(one["kind"]) == ["volume", "volume", "thumbnail"] and list(one["download"]) == [True, True, False]
    assert one["url"].iloc[0].startswith("https://storage.googleapis.com/idc-open-data/uuid-") and one["url"].iloc[0].endswith(".dcm")
    info = json.loads((meta / "manifest.json").read_text())
    assert info["gdc_data_release"] == "Data Release X" and info["n_slides"] == 58 and info["exclusions"]["no_mpp"] == 1
    summary = (meta / "summary.txt").read_text()
    for needle in ("プロジェクト別", "除外理由", "分割", "IDC の網羅", "no_mpp", "TCGA-AA", "TCGA-BB", "暫定"):
        assert needle in summary
    assert calls == {"query": 1, "probe": 1}
    # 絶対パスを slides.parquet に入れない
    assert not df["mask_file"].dropna().str.startswith("/").any()
    assert "58" in capsys.readouterr().out


def test_query_cache_and_projects_filter(world):
    ws = make_ws(world)
    src, calls = world.sources()
    manifest.build_manifest(ws, sources=src)
    manifest.build_manifest(ws, sources=src)
    assert calls["query"] == 1  # 2 回目は GDC の一覧をキャッシュから
    df = manifest.build_manifest(ws, projects=["TCGA-BB"], sources=src)
    assert set(df["project"]) == {"TCGA-BB"} and calls["query"] == 1  # 全体のキャッシュから絞る
    manifest.build_manifest(ws, refresh_gdc=True, sources=src)
    assert calls["query"] == 2
    cached = json.loads(gzip.decompress((ws.meta / "gdc_query.json.gz").read_bytes()))
    assert cached["projects"] is None and len(cached["hits"]) == 58 and cached["data_release"] == "Data Release X"


def test_restricted_cache_does_not_serve_a_wider_request(world):
    ws = make_ws(world)
    src, calls = world.sources()
    manifest.build_manifest(ws, projects=["TCGA-BB"], sources=src)
    assert calls["query"] == 1
    df = manifest.build_manifest(ws, sources=src)
    assert calls["query"] == 2 and df["project"].nunique() == 2


def test_holdout_split_does_not_depend_on_exclusions(world):
    """マスクの有無で除外が変わっても，ホールドアウトの患者は変わらない．"""
    ws = make_ws(world)
    src, _ = world.sources()
    before = manifest.build_manifest(ws, sources=src).set_index("slide_id")["split"]
    world.write_mask(next(s for s in world.slides if s["barcode"] == barcode("BB", 0))["file_name"], (1000 + PAD[0], 800 + PAD[1]))
    after = manifest.refresh_masks(ws).set_index("slide_id")["split"]
    assert (before == after.loc[before.index]).all()


def test_refresh_masks_updates_without_network(world, monkeypatch):
    ws = make_ws(world)
    src, calls = world.sources()
    df = manifest.build_manifest(ws, sources=src)
    assert reason_of(df, barcode("BB", 0)) == "no_mask"
    # 通信するものは使わせない
    monkeypatch.setattr(manifest, "live_sources", lambda ws: pytest.fail("network"))
    late = next(s for s in world.slides if s["barcode"] == barcode("BB", 0))
    world.write_mask(late["file_name"], (1000 + PAD[0], 800 + PAD[1]))
    # 展開途中の欠けた PNG は no_mask のまま
    partial = next(s for s in world.slides if s["barcode"] == barcode("AA", 3))
    world.write_mask(partial["file_name"], (1000, 800))
    p = world.masks / "AA" / "mask_qc" / f"{partial['file_name']}_mask.png"
    p.write_bytes(p.read_bytes()[:-30])
    df2 = manifest.refresh_masks(ws)
    assert reason_of(df2, barcode("BB", 0)) == ""
    assert reason_of(df2, barcode("AA", 3)) == "no_mask"
    assert df2.set_index("slide_barcode").loc[barcode("AA", 3), "mask_status"] == "unreadable"
    # ヘッダ・IDC の列は変わらない
    keep = ["slide_id", "mpp", "width", "height", "source", "idc_series_uid", "download_bytes", "split"]
    pd.testing.assert_frame_equal(df[keep].sort_values("slide_id").reset_index(drop=True), df2[keep].sort_values("slide_id").reset_index(drop=True))
    assert calls == {"query": 1, "probe": 1}
    # 展開が終わったら拾われる
    world.write_mask(partial["file_name"], (1000 + PAD[0], 800 + PAD[1]))
    assert reason_of(manifest.refresh_masks(ws), barcode("AA", 3)) == ""
    assert json.loads((ws.meta / "manifest.json").read_text())["masks_refreshed_at"]


def test_refresh_masks_requires_an_existing_manifest(world):
    with pytest.raises(SystemExit):
        manifest.refresh_masks(make_ws(world))


def test_normalize_projects():
    assert manifest.normalize_projects(None) is None
    assert manifest.normalize_projects(["brca", "TCGA-LUAD,lusc", " TCGA-CHOL "]) == ["TCGA-BRCA", "TCGA-CHOL", "TCGA-LUAD", "TCGA-LUSC"]
    assert manifest.normalize_projects([",", ""]) is None


def test_exclusion_priority():
    base = {
        "header_ok": True, "mpp": 0.25, "idc_status": "unique", "source": "idc", "idc_dims_match": True, "mask_status": "ok",
    }
    rows = [
        dict(base),
        dict(base, header_ok=False, mpp=float("nan"), mask_status="missing"),  # ヘッダ不可が最優先
        dict(base, mpp=float("nan"), mask_status="missing"),  # MPP なし > マスクなし
        dict(base, idc_status="ambiguous", source="gdc", mask_status="missing"),
        dict(base, idc_dims_match=False, mask_status="size_mismatch"),
        dict(base, mask_status="missing"),
        dict(base, mask_status="unreadable"),
        dict(base, mask_status="size_mismatch"),
        dict(base, idc_dims_match=pd.NA),  # 不明は除外しない
        dict(base, mask_status="ambiguous"),  # 患者 ID だけの名前で割り当てを決められない
        dict(base, mpp=float("nan"), mask_status="ambiguous"),  # MPP なし > マスクが曖昧
    ]
    df = pd.DataFrame(rows)
    df["idc_dims_match"] = pd.array(df["idc_dims_match"], dtype="boolean")
    out = manifest.apply_exclusions(df)
    assert list(out["exclude_reason"]) == [
        "", "header_failed", "no_mpp", "idc_ambiguous", "dims_mismatch", "no_mask", "no_mask", "mask_mismatch", "", "mask_ambiguous", "no_mpp",
    ]  # fmt: skip
    assert list(out["included"]) == [True, False, False, False, False, False, False, False, True, False, False]


@pytest.mark.network
def test_live_manifest_for_a_small_project(tmp_path):
    """実際の GDC・IDC で TCGA-CHOL（DX 39 枚）のマニフェストを作る．マスクの置き場は空なので全部 no_mask になる．"""
    ws = Workspace(root=tmp_path / "work", cfg=load_config([DEFAULT_CONFIG], auto_local=False), masks_dir=tmp_path / "masks")
    df = manifest.build_manifest(ws, projects=["TCGA-CHOL"])
    assert len(df) > 30 and set(df["project"]) == {"TCGA-CHOL"}
    assert df["header_ok"].all() and df["has_mpp"].all() and (df["source"] == "idc").all()
    assert (df["idc_dims_match"] == True).all()  # noqa: E712
    assert (df["exclude_reason"] == "no_mask").all()
    assert (df["split"] == "holdout").sum() >= 10 and df["patient_id"].nunique() > 30
    inst = pd.read_parquet(ws.idc_instances_parquet)
    assert inst["download"].any() and inst["url"].str.startswith("https://storage.googleapis.com/idc-open-data/").all()
