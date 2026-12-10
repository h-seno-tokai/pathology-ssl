import json
import struct

import pytest

from pathssl.data.sources import gdc
from tests.data.support.tiff_builder import APERIO, build_tiff


def fetch_from(data: bytes):
    calls = []

    def fetch(offset: int, length: int) -> bytes:
        calls.append((offset, length))
        return data[offset : offset + length]

    fetch.calls = calls
    return fetch


# --------------------------------------------------------------------------- バーコード


def test_parse_slide_barcode():
    b = gdc.parse_slide_barcode("TCGA-3C-AALI-01Z-00-DX1")
    assert b.patient_id == "TCGA-3C-AALI"
    assert b.tss_code == "3C"
    assert b.sample_type_code == "01"
    assert (b.vial, b.portion, b.slide) == ("Z", "00", "DX1")


@pytest.mark.parametrize("code", ["01", "06", "11", "02", "05", "07"])
def test_sample_type_code(code):
    assert gdc.parse_slide_barcode(f"TCGA-XX-1234-{code}A-01-DX2").sample_type_code == code


@pytest.mark.parametrize("bad", ["", "TCGA-3C-AALI", "TCGA-3C-AALI-01Z-00", "foo", "TCGA-3C-AALI-1Z-00-DX1"])
def test_parse_slide_barcode_rejects(bad):
    with pytest.raises(ValueError):
        gdc.parse_slide_barcode(bad)


def test_barcode_from_file_name():
    name = "TCGA-3C-AALI-01Z-00-DX1.F6E9A5DF-D8FB-45CF-B4BD-C6B76294C291.svs"
    assert gdc.barcode_from_file_name(name) == "TCGA-3C-AALI-01Z-00-DX1"
    assert gdc.barcode_from_file_name("TCGA-44-A47B-01Z-00-DX1.svs") == "TCGA-44-A47B-01Z-00-DX1"


def test_sample_type_names():
    assert gdc.SAMPLE_TYPES["01"] == "Primary Solid Tumor"
    assert gdc.SAMPLE_TYPES["06"] == "Metastatic"
    assert gdc.SAMPLE_TYPES["11"] == "Solid Tissue Normal"


# --------------------------------------------------------------------------- 欠損値・臨床項目


@pytest.mark.parametrize("v", [None, float("nan"), "", "  ", "Not Reported", "not reported", "Unknown", "unknown", "--"])
def test_is_missing_true(v):
    assert gdc.is_missing(v)


@pytest.mark.parametrize("v", ["Adenocarcinoma, NOS", 0, 26538, "white"])
def test_is_missing_false(v):
    assert not gdc.is_missing(v)


def test_first_valid_skips_missing():
    assert gdc.first_valid(["Not Reported", None, " Lung ", "Breast"]) == "Lung"
    assert gdc.first_valid(["unknown", "--"]) is None
    assert gdc.first_valid([None, 26538, 100]) == 26538


def _hit(**over):
    case = {
        "primary_site": "Bronchus and lung",
        "disease_type": "Adenomas and Adenocarcinomas",
        "submitter_id": "TCGA-38-4631",
        "project": {"project_id": "TCGA-LUAD"},
        "tissue_source_site": {"code": "38", "name": "UNC"},
        "diagnoses": [
            {"primary_diagnosis": "Not Reported", "tissue_or_organ_of_origin": "Not Reported", "age_at_diagnosis": None},
            {"primary_diagnosis": "Adenocarcinoma, NOS", "tissue_or_organ_of_origin": "Upper lobe, lung", "age_at_diagnosis": 26538},
            {"primary_diagnosis": "Other", "tissue_or_organ_of_origin": "Breast, NOS", "age_at_diagnosis": 100},
        ],
        "demographic": {"race": "not reported"},
    }
    hit = {
        "id": "f28b9a47",
        "file_id": "f28b9a47",
        "file_name": "TCGA-38-4631-01Z-00-DX1.5e0c873a.svs",
        "file_size": "1234",
        "md5sum": "abc",
        "cases": [case],
    }
    hit.update(over)
    return hit


def test_flatten_hit_histology_is_first_non_missing():
    r = gdc.flatten_hit(_hit())
    assert r["histology"] == "Adenocarcinoma, NOS"
    assert r["organ_of_origin"] == "Upper lobe, lung"
    assert r["age_at_diagnosis_days"] == 26538
    assert r["race"] is None
    assert r["project"] == "TCGA-LUAD"
    assert r["patient_id"] == "TCGA-38-4631"
    assert r["tss_name_gdc"] == "UNC"
    assert r["file_size"] == 1234


def test_flatten_hit_without_cases():
    r = gdc.flatten_hit(_hit(cases=[]))
    assert r["patient_id"] is None and r["histology"] is None and r["n_cases"] == 0


# --------------------------------------------------------------------------- 一覧の取得


def test_build_filters_with_projects():
    f = gdc.build_filters(["TCGA-LUAD", "TCGA-BRCA"])
    fields = {c["content"]["field"]: c["content"]["value"] for c in f["content"]}
    assert fields["cases.project.program.name"] == ["TCGA"]
    assert fields["data_type"] == ["Slide Image"]
    assert fields["experimental_strategy"] == ["Diagnostic Slide"]
    assert fields["data_format"] == ["SVS"]
    assert fields["access"] == ["open"]
    assert fields["cases.project.project_id"] == ["TCGA-BRCA", "TCGA-LUAD"]
    assert "cases.project.project_id" not in {c["content"]["field"] for c in gdc.build_filters()["content"]}


def test_query_dx_files_paginates():
    all_hits = [_hit(file_id=f"id{i}", id=f"id{i}") for i in range(7)]
    seen = []

    def post(url, payload, **kw):
        seen.append(payload["from"])
        page = all_hits[payload["from"] : payload["from"] + payload["size"]]
        return {"data": {"hits": page, "pagination": {"total": len(all_hits)}}}

    out = gdc.query_dx_files(page_size=3, post=post)
    assert [h["file_id"] for h in out["hits"]] == [f"id{i}" for i in range(7)]
    assert seen == [0, 3, 6]
    assert out["total"] == 7


def test_query_dx_files_detects_short_result():
    def post(url, payload, **kw):
        return {"data": {"hits": [], "pagination": {"total": 5}}}

    with pytest.raises(RuntimeError):
        gdc.query_dx_files(post=post)


# --------------------------------------------------------------------------- TSS コード表

TSS_HTML = """
<html><body>
<table><tbody><tr><td><a href="/">Data Portal</a></td><td>Website</td></tr></tbody></table>
<table>
<thead><tr><th>TSS Code</th><th>Source Site</th><th>Study Name</th><th>BCR</th></tr></thead>
<tbody>
<tr><td>01</td><td>International   Genomics Consortium</td><td>Ovarian serous cystadenocarcinoma</td><td>IGC</td></tr>
<tr><td>1Z</td><td>Johns Hopkins &amp; Co</td><td>Thymoma</td><td>NCH</td></tr>
<tr><td>3X</td><td>Alberta Health Services</td><td>Cholangiocarcinoma</td><td>NCH</td></tr>
</tbody></table></body></html>
"""


def test_parse_tss_table():
    t = gdc.parse_tss_table(TSS_HTML)
    assert t["01"] == {"source_site": "International Genomics Consortium", "study_name": "Ovarian serous cystadenocarcinoma", "bcr": "IGC"}
    assert t["1Z"]["source_site"] == "Johns Hopkins & Co"
    assert set(t) == {"01", "1Z", "3X"}


def test_parse_tss_table_requires_the_table():
    with pytest.raises(ValueError):
        gdc.parse_tss_table("<table><tr><td>x</td></tr></table>")


# --------------------------------------------------------------------------- Aperio の説明文


def test_parse_aperio_description_keeps_only_needed_fields():
    d = gdc.parse_aperio_description(APERIO)
    assert d == {"is_aperio": True, "app_mag": 40.0, "mpp": 0.252, "scanscope_id": "SS1234", "scan_date": "12/29/09"}
    # User / Filename は読み取り結果に現れない
    assert "secret-name" not in json.dumps(d)
    assert "00000000" not in json.dumps(d)


def test_parse_aperio_description_without_mpp():
    d = gdc.parse_aperio_description("Aperio Image Library v10 \r\n1000x1000|AppMag = 20|Date = 01/02/03")
    assert d["mpp"] is None and d["app_mag"] == 20.0 and d["scan_date"] == "01/02/03"


@pytest.mark.parametrize("value", ["0", "-1", "abc", "nan", "inf", ""])
def test_parse_aperio_description_rejects_bad_mpp(value):
    assert gdc.parse_aperio_description(f"Aperio x|MPP = {value}")["mpp"] is None


def test_parse_aperio_description_first_occurrence_wins():
    d = gdc.parse_aperio_description("Aperio x|MPP = 0.5|MPP = 0.25|AppMag = 20|AppMag = 40")
    assert d["mpp"] == 0.5 and d["app_mag"] == 20.0


def test_parse_aperio_description_non_aperio():
    d = gdc.parse_aperio_description("some other scanner|MPP = 0.4")
    assert d["is_aperio"] is False and d["mpp"] == 0.4


# --------------------------------------------------------------------------- TIFF（合成ヘッダ）


@pytest.mark.parametrize("big", [False, True])
@pytest.mark.parametrize("bo", ["<", ">"])
def test_parse_svs_header_all_variants(big, bo):
    data = build_tiff(big=big, byte_order=bo)
    info = gdc.parse_svs_header(fetch_from(data))
    assert info["tiff"] == ("bigtiff" if big else "classic")
    assert (info["width"], info["height"], info["compression"]) == (46000, 32914, 7)
    assert info["mpp"] == 0.252 and info["app_mag"] == 40.0
    assert info["scanscope_id"] == "SS1234" and info["scan_date"] == "12/29/09"


@pytest.mark.parametrize("big", [False, True])
@pytest.mark.parametrize("bo", ["<", ">"])
def test_parse_svs_header_ifd_at_file_end(big, bo):
    """IFD が先頭の窓の外（末尾側）にあっても 2 回の Range 要求で読める．"""
    data = build_tiff(big=big, byte_order=bo, ifd_offset_padding=200_000)
    fetch = fetch_from(data)
    info = gdc.parse_svs_header(fetch)
    assert info["mpp"] == 0.252 and info["width"] == 46000
    assert info["requests"] == 2
    assert len(fetch.calls) == 2 and fetch.calls[0] == (0, 16384)


def test_parse_svs_header_ifd_near_start_needs_one_request():
    fetch = fetch_from(build_tiff())
    info = gdc.parse_svs_header(fetch)
    assert info["requests"] == 1 and len(fetch.calls) == 1


@pytest.mark.parametrize("compression", [7, 33003, 33005, None])
def test_compression_tag(compression):
    info = gdc.parse_svs_header(fetch_from(build_tiff(compression=compression)))
    assert info["compression"] == compression


def test_short_and_long_dimension_types():
    for as_long in (True, False):
        info = gdc.parse_svs_header(fetch_from(build_tiff(width=1234, height=567, width_as_long=as_long)))
        assert (info["width"], info["height"]) == (1234, 567)


def test_inline_description_when_short():
    # ASCII が 4 バイト以下（NUL 込み）ならインライン，BigTIFF は 8 バイト以下
    info = gdc.parse_svs_header(fetch_from(build_tiff(description="abc")))
    assert info["mpp"] is None and info["width"] == 46000
    info = gdc.parse_svs_header(fetch_from(build_tiff(big=True, description="abcdefg")))
    assert info["mpp"] is None


def test_missing_description_gives_no_mpp():
    info = gdc.parse_svs_header(fetch_from(build_tiff(description="")))
    assert info["mpp"] is None and info["is_aperio"] is False


@pytest.mark.parametrize(
    "data",
    [b"", b"II", b"PK\x03\x04" + b"\x00" * 100, b"II*\x00" + b"\xff\xff\xff\xff" + b"\x00" * 64, b"II+\x00\x07\x00\x00\x00" + b"\x00" * 64],
)
def test_parse_rejects_non_tiff(data):
    with pytest.raises(gdc.TiffError):
        gdc.parse_svs_header(fetch_from(data))


def test_parse_rejects_truncated_ifd():
    data = build_tiff()[:30]
    with pytest.raises(gdc.TiffError):
        gdc.parse_svs_header(fetch_from(data))


def test_big_endian_header_bytes_are_really_big_endian():
    data = build_tiff(byte_order=">")
    assert data[:2] == b"MM" and struct.unpack(">H", data[2:4])[0] == 42
    data = build_tiff(big=True, byte_order="<")
    assert data[:2] == b"II" and struct.unpack("<H", data[2:4])[0] == 43


# --------------------------------------------------------------------------- 並列取得とキャッシュ


def test_probe_headers_caches_and_retries_failures(tmp_path):
    tiffs = {"a": build_tiff(width=100), "b": build_tiff(big=True, byte_order=">", width=200), "c": build_tiff(width=300)}
    attempts = {"c": 0}
    log = []

    def fetcher(file_id):
        def fetch(offset, length):
            log.append(file_id)
            if file_id == "c":
                attempts["c"] += 1
                if attempts["c"] == 1:
                    raise OSError("boom")
            return tiffs[file_id][offset : offset + length]

        return fetch

    cache = tmp_path / "headers.jsonl"
    out = gdc.probe_headers(["a", "b", "c"], cache, workers=2, passes=2, fetcher=fetcher)
    assert {k: v["ok"] for k, v in out.items()} == {"a": True, "b": True, "c": True}
    assert out["b"]["width"] == 200 and out["b"]["tiff"] == "bigtiff"
    n_after_first = len(log)

    # 2 回目はキャッシュだけで済み，Range 要求を出さない
    out2 = gdc.probe_headers(["a", "b", "c"], cache, workers=2, fetcher=fetcher)
    assert len(log) == n_after_first
    assert out2["c"]["width"] == 300
    # キャッシュにはユーザー名やファイル名の項目が入らない
    text = cache.read_text()
    assert "secret-name" not in text and "00000000-1111" not in text


def test_probe_headers_records_persistent_failure(tmp_path):
    def fetcher(file_id):
        def fetch(offset, length):
            raise OSError("down")

        return fetch

    cache = tmp_path / "h.jsonl"
    out = gdc.probe_headers(["x"], cache, workers=1, passes=2, fetcher=fetcher)
    assert out["x"]["ok"] is False and "down" in out["x"]["error"]
    # 失敗は次回に再試行される
    ok = {"x": build_tiff()}
    out = gdc.probe_headers(["x"], cache, workers=1, fetcher=lambda fid: (lambda o, n: ok[fid][o : o + n]))
    assert out["x"]["ok"] is True


# --------------------------------------------------------------------------- ネットワーク


@pytest.mark.network
def test_live_probe_and_query_chol():
    q = gdc.query_dx_files(["TCGA-CHOL"])
    assert q["total"] == len(q["hits"]) > 30
    rec = gdc.probe_one(q["hits"][0]["file_id"])
    assert rec["ok"] and rec["width"] > 10000 and 0.2 < rec["mpp"] < 0.6


@pytest.mark.network
def test_live_tss_table():
    t = gdc.fetch_tss_table()
    assert len(t) > 100 and t["01"]["source_site"]


def test_fetch_tss_table_uses_and_writes_cache(tmp_path, monkeypatch):
    rows = "".join(f"<tr><td>{i:02X}</td><td>Site {i}</td><td>Study</td><td>BCR</td></tr>" for i in range(150))
    html = f"<table><tr><th>TSS Code</th><th>Source Site</th><th>Study Name</th><th>BCR</th></tr>{rows}</table>"
    calls = []
    monkeypatch.setattr(gdc.net, "get_text", lambda url, **kw: calls.append(url) or html)
    cache = tmp_path / "meta" / "tss.json"
    first = gdc.fetch_tss_table(cache, url="http://example.invalid/tss")
    assert len(first) == 150 and first["0A"]["source_site"] == "Site 10" and calls == ["http://example.invalid/tss"]
    again = gdc.fetch_tss_table(cache, url="http://example.invalid/tss")
    assert again == first and len(calls) == 1  # 2 回目はキャッシュ
    gdc.fetch_tss_table(cache, url="http://example.invalid/tss", refresh=True)
    assert len(calls) == 2


def test_fetch_tss_table_rejects_a_truncated_table(tmp_path, monkeypatch):
    html = "<table><tr><th>TSS Code</th><th>Source Site</th></tr><tr><td>01</td><td>A</td></tr></table>"
    monkeypatch.setattr(gdc.net, "get_text", lambda url, **kw: html)
    with pytest.raises(RuntimeError):
        gdc.fetch_tss_table(tmp_path / "t.json")
    assert not (tmp_path / "t.json").exists()
