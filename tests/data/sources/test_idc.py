import base64
import hashlib

import pandas as pd
import pytest

from pathssl.data.sources import idc


def row(uid, barcode, w, h, **kw):
    r = {"series_uid": uid, "series_uuid": f"u-{uid}", "barcode": barcode, "width": w, "height": h}
    r.update(kw)
    return r


# --------------------------------------------------------------------------- シリーズの選択


def test_choose_series_absent():
    c = idc.choose_series([], 100, 200)
    assert c.status == "absent" and c.series is None and c.n_candidates == 0


def test_choose_series_unique_reports_dims_match():
    ok = idc.choose_series([row("s1", "B", 100, 200)], 100, 200)
    assert ok.status == "unique" and ok.dims_match is True and ok.series["series_uid"] == "s1"
    bad = idc.choose_series([row("s1", "B", 100, 201)], 100, 200)
    assert bad.status == "unique" and bad.dims_match is False and bad.series is not None
    unknown = idc.choose_series([row("s1", "B", 100, 200)], None, None)
    assert unknown.status == "unique" and unknown.dims_match is None
    na = idc.choose_series([row("s1", "B", pd.NA, pd.NA)], 100, 200)
    assert na.dims_match is None


def test_choose_series_ties_are_broken_by_level0_size():
    cands = [row("old", "B", 90, 200), row("new", "B", 100, 200), row("odd", "B", 100, 199)]
    c = idc.choose_series(cands, 100, 200)
    assert c.status == "by_size" and c.series["series_uid"] == "new" and c.n_candidates == 3 and c.dims_match is True


def test_choose_series_still_ambiguous_is_excluded():
    twins = [row("a", "B", 100, 200), row("b", "B", 100, 200)]
    assert idc.choose_series(twins, 100, 200).status == "ambiguous"  # 大きさが同じ
    assert idc.choose_series(twins, 100, 201).status == "ambiguous"  # どちらも一致しない
    assert idc.choose_series(twins, None, None).status == "ambiguous"  # ヘッダがない
    assert idc.choose_series(twins, 100, 200).series is None


def test_group_series_by_barcode():
    s = pd.DataFrame([row("a", "B1", 1, 1), row("b", "B1", 2, 2), row("c", "B2", 3, 3)])
    g = idc.group_series_by_barcode(s)
    assert sorted(x["series_uid"] for x in g["B1"]) == ["a", "b"] and len(g["B2"]) == 1


# --------------------------------------------------------------------------- インスタンス


@pytest.mark.parametrize(
    "image_type, kind",
    [
        (["DERIVED", "PRIMARY", "VOLUME", "NONE"], "volume"),
        (["DERIVED", "PRIMARY", "VOLUME", "RESAMPLED"], "volume"),
        (["DERIVED", "PRIMARY", "THUMBNAIL", "RESAMPLED"], "thumbnail"),
        (["ORIGINAL", "PRIMARY", "LABEL"], "label"),
        (["ORIGINAL", "PRIMARY", "OVERVIEW", "NONE"], "overview"),
        (["ORIGINAL"], "other"),
        (None, "other"),
    ],
)
def test_image_kind(image_type, kind):
    assert idc.image_kind(image_type) == kind


def make_indices(tmp_path):
    idc_index = pd.DataFrame(
        {
            "collection_id": ["tcga_brca", "tcga_brca", "nlst", "tcga_luad"],
            "PatientID": ["P1", "P1", "P9", "P2"],
            "SeriesInstanceUID": ["S1", "S2", "S3", "S4"],
            "Modality": ["SM", "SM", "SM", "CT"],
            "crdc_series_uuid": ["U1", "U2", "U3", "U4"],
            "series_size_MB": [10.0, 20.0, 30.0, 40.0],
            "instanceCount": [3, 2, 1, 1],
        }
    )
    sm = pd.DataFrame(
        {
            "SeriesInstanceUID": ["S1", "S2", "S3"],
            "ContainerIdentifier": ["TCGA-AA-0001-01Z-00-DX1", " TCGA-AA-0001-01Z-00-DX2 ", "OTHER"],
            "min_PixelSpacing_2sf": [0.00025, 0.0005, 0.001],
            "max_TotalPixelMatrixColumns": [1000, 500, 10],
            "max_TotalPixelMatrixRows": [800, 400, 10],
            "ObjectiveLensPower": [40, 20, 10],
        }
    )
    inst = pd.DataFrame(
        {
            "SOPInstanceUID": ["i1", "i2", "i3", "i4", "i5"],
            "SeriesInstanceUID": ["S1", "S1", "S1", "S2", "S2"],
            "PixelSpacing_0": [0.00025, 0.001, 0.02, 0.0005, 0.0005],
            "ImageType": [
                ["DERIVED", "PRIMARY", "VOLUME", "NONE"],
                ["DERIVED", "PRIMARY", "VOLUME", "RESAMPLED"],
                ["DERIVED", "PRIMARY", "THUMBNAIL", "RESAMPLED"],
                ["DERIVED", "PRIMARY", "VOLUME", "NONE"],
                ["DERIVED", "PRIMARY", "VOLUME", "RESAMPLED"],
            ],
            "TransferSyntaxUID": ["1.2.840.10008.1.2.4.50"] * 5,
            "instance_size": [700, 100, 5, 300, 50],
            "TotalPixelMatrixColumns": [1000, 250, 64, 500, 125],
            "TotalPixelMatrixRows": [800, 200, 51, 400, 100],
            "crdc_instance_uuid": ["c1", "c2", "c3", "c4", "c5"],
        }
    )
    d = tmp_path / "idx"
    d.mkdir()
    idc_index.to_parquet(d / "idc_index.parquet")
    sm.to_parquet(d / "sm_index.parquet")
    inst.to_parquet(d / "sm_instance_index.parquet")
    return d


@pytest.fixture()
def fake_indices(tmp_path, monkeypatch):
    d = make_indices(tmp_path)
    monkeypatch.setattr(idc, "idc_index_path", lambda cache_dir, version=idc.IDC_VERSION: d / "idc_index.parquet")
    monkeypatch.setattr(idc, "ensure_release_parquet", lambda name, cache_dir, **kw: d / f"{name}.parquet")
    return d


def test_load_tcga_series_filters_and_renames(fake_indices):
    s = idc.load_tcga_series(fake_indices)
    assert sorted(s["series_uid"]) == ["S1", "S2"]  # SM かつ tcga_ のみ（空白は除く）
    s1 = s.set_index("series_uid").loc["S1"]
    assert s1["barcode"] == "TCGA-AA-0001-01Z-00-DX1" and s1["width"] == 1000 and s1["height"] == 800
    assert s1["pixel_spacing_um"] == pytest.approx(0.25) and s1["series_uuid"] == "U1"
    assert s.set_index("series_uid").loc["S2", "barcode"] == "TCGA-AA-0001-01Z-00-DX2"


def test_load_instances_and_aggregates(fake_indices):
    inst = idc.load_instances({"S1", "S2"}, fake_indices)
    assert len(inst) == 5
    s1 = inst[inst["series_uid"] == "S1"]
    assert list(s1["width"]) == [1000, 250, 64]  # 幅の大きい順（レベル 0 が先頭）
    assert list(s1["kind"]) == ["volume", "volume", "thumbnail"]
    agg = idc.series_aggregates(inst).set_index("series_uid")
    assert agg.loc["S1", "n_instances"] == 3 and agg.loc["S1", "n_volume"] == 2
    assert agg.loc["S1", "volume_bytes"] == 800  # サムネイル（5 B）は数えない
    assert (agg.loc["S1", "l0_width"], agg.loc["S1", "l0_height"]) == (1000, 800)
    assert agg.loc["S1", "l0_pixel_spacing_um"] == pytest.approx(0.25)
    assert agg.loc["S2", "volume_bytes"] == 350


def test_series_aggregates_without_volume_instances():
    inst = pd.DataFrame(
        {
            "series_uid": ["S"],
            "kind": ["thumbnail"],
            "width": pd.array([64], dtype="Int64"),
            "height": pd.array([51], dtype="Int64"),
            "instance_size": pd.array([5], dtype="Int64"),
            "pixel_spacing_um": [20.0],
        }
    )
    agg = idc.series_aggregates(inst)
    assert agg.loc[0, "n_volume"] == 0 and agg.loc[0, "volume_bytes"] == 0 and pd.isna(agg.loc[0, "l0_width"])


# --------------------------------------------------------------------------- URL・ハッシュ


def test_instance_url():
    assert idc.instance_url("SER", "INS") == "https://storage.googleapis.com/idc-open-data/SER/INS.dcm"


def test_parse_goog_hash_and_md5_hex():
    md5 = hashlib.md5(b"hello").digest()
    header = f"crc32c=AAAAAA==, md5={base64.b64encode(md5).decode()}"
    parsed = idc.parse_goog_hash(header)
    assert parsed["md5"] == md5 and parsed["crc32c"] == b"\x00\x00\x00\x00"
    assert idc.goog_md5_hex(header) == hashlib.md5(b"hello").hexdigest()
    assert idc.goog_md5_hex("crc32c=AAAAAA==") is None
    assert idc.goog_md5_hex(None) is None and idc.parse_goog_hash("md5=!!!notbase64") == {}


def test_verify_download(tmp_path):
    p = tmp_path / "x.dcm"
    p.write_bytes(b"hello")
    good = hashlib.md5(b"hello").hexdigest()
    assert idc.verify_download(p, size=5, md5_hex=good, expected_md5_hex=good) == (True, "ok")
    assert idc.verify_download(p, size=5, md5_hex=good, expected_md5_hex=None)[0] is True
    assert idc.verify_download(p, size=6, md5_hex=good, expected_md5_hex=good)[0] is False
    assert idc.verify_download(p, size=5, md5_hex="0" * 32, expected_md5_hex=good)[0] is False


# --------------------------------------------------------------------------- 索引ファイルの取得


def test_ensure_release_parquet_downloads_verifies_and_caches(tmp_path):
    payload = b"parquet-bytes"
    sha = hashlib.sha256(payload).hexdigest()
    calls = {"text": [], "dl": []}

    def get_text(url, **kw):
        calls["text"].append(url)
        return f"{sha}  sm_index.parquet\n"

    def download(url, dest, *, sha256=None, **kw):
        calls["dl"].append(url)
        assert sha256 == sha
        dest.write_bytes(payload)

    p = idc.ensure_release_parquet("sm_index", tmp_path, version="24.2.2", get_text=get_text, download=download)
    assert p.read_bytes() == payload
    assert calls["text"] == ["https://github.com/ImagingDataCommons/idc-index-data/releases/download/24.2.2/sm_index.parquet.sha256"]
    assert calls["dl"] == ["https://github.com/ImagingDataCommons/idc-index-data/releases/download/24.2.2/sm_index.parquet"]
    # 2 回目は通信しない
    idc.ensure_release_parquet("sm_index", tmp_path, get_text=lambda *a, **k: pytest.fail("network"), download=lambda *a, **k: pytest.fail("network"))
    # 壊れたら取り直す
    p.write_bytes(b"corrupt")
    idc.ensure_release_parquet("sm_index", tmp_path, get_text=get_text, download=download)
    assert p.read_bytes() == payload and len(calls["dl"]) == 2


def test_idc_index_path_checks_the_pinned_version(monkeypatch, tmp_path):
    import idc_index_data

    monkeypatch.setattr(idc_index_data, "__version__", "99.0.0")
    with pytest.raises(RuntimeError, match="24.2.2"):
        idc.idc_index_path(tmp_path)


@pytest.mark.network
def test_live_instance_url_headers():
    """IDC v24 の実在のインスタンス（サムネイル）で，GCS の大きさと x-goog-hash の md5 が取れることを確かめる．"""
    from pathssl.data.core import net

    url = idc.instance_url("d00ae2bb-d827-46e5-b413-bd20f924b6e1", "d90ce291-cc4a-4568-a05d-06489ef39630")
    resp = net.request(url, method="HEAD")
    assert int(resp.headers["content-length"]) == 2624904
    assert idc.goog_md5_hex(resp.headers.get("x-goog-hash")) is not None
