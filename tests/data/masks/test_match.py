import pytest
from PIL import Image

from pathssl.data.masks import match
from pathssl.data.masks.match import SizeRule, SlideKey

UUID = "F6E9A5DF-D8FB-45CF-B4BD-C6B76294C291"
BARCODE = "TCGA-3C-AALI-01Z-00-DX1"
NAME = f"{BARCODE}.{UUID}.svs"
PATIENT = "TCGA-3C-AALI"
W, H, MPP = 4500, 3000, 0.25  # 理論上のマスクの大きさ: 1.5 µm/px で 750 × 500，1.0 µm/px で 1125 × 750
RULE = SizeRule()


def write_mask(root, directory, file_name, size=(40, 30), mode="L"):
    """``<file_name>_mask.png``（file_name は ``.svs`` まで）を書く．"""
    d = root / directory / "mask_qc"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{file_name}_mask.png"
    Image.new(mode, size).save(path)
    return path


def slide(file_name=NAME, barcode=BARCODE, patient=PATIENT, w=W, h=H, mpp=MPP):
    return SlideKey(file_name, barcode, patient, w, h, mpp)


def only(index, s, rule=RULE):
    return match.match_masks(index, [s], rule)[0]


# --------------------------------------------------------------------------- 走査・名前の分類


@pytest.mark.parametrize(
    "name, barcode, patient",
    [
        (f"{BARCODE}.{UUID}.svs".lower(), BARCODE.lower(), None),
        (f"_{BARCODE}.{UUID}.svs".lower(), BARCODE.lower(), None),
        (f"{BARCODE}.{UUID} (1).svs".lower(), BARCODE.lower(), None),
        (f"{BARCODE}.{UUID} QC.svs".lower(), BARCODE.lower(), None),
        (f"{BARCODE}.{UUID}_.svs".lower(), BARCODE.lower(), None),
        (f"{BARCODE}.svs".lower(), BARCODE.lower(), None),
        (f"NCI-GDC_legacy_TCGA_TCGA-KIRC_Other_Diagnostic_image_9ce72cfc-39d3-4876-b867-8478e525b4c3_{BARCODE}.{UUID}.svs".lower(), BARCODE.lower(), None),
        ("tcga-xf-a9sj.svs", None, "tcga-xf-a9sj"),
        ("tcga-xf-a9sj (1).svs", None, "tcga-xf-a9sj"),
        ("tcga-uw-a72r-0.svs", None, "tcga-uw-a72r"),
        ("_tcga-kl-8329-0.svs", None, "tcga-kl-8329"),
        ("something-else.svs", None, None),
    ],
)
def test_classify_name(name, barcode, patient):
    assert match.classify_name(name) == (barcode, patient)


def test_scan_finds_masks_and_reads_headers(tmp_path):
    write_mask(tmp_path, "LUAD", NAME, size=(123, 45))
    write_mask(tmp_path, "LUAD_2", NAME)  # 同じ名前が別の tar にもある
    write_mask(tmp_path, "BLCA", "TCGA-XF-A9SJ (1).svs")
    (tmp_path / ".hidden" / "mask_qc").mkdir(parents=True)
    Image.new("L", (3, 3)).save(tmp_path / ".hidden" / "mask_qc" / "TCGA-00-0000-01Z-00-DX1.svs_mask.png")
    (tmp_path / "ACC.tar").write_bytes(b"x")  # tar 自体は無視
    idx = match.scan_masks(tmp_path)
    assert idx.n_names == 2 and idx.n_files == 3
    first = idx.by_name[NAME.lower()][0]
    assert first.rel == f"LUAD/mask_qc/{NAME}_mask.png" and (first.width, first.height, first.usable) == (123, 45, True)
    assert [f.name for f in idx.by_patient["tcga-xf-a9sj"]] == ["tcga-xf-a9sj (1).svs"] and BARCODE.lower() in idx.by_barcode
    assert match.scan_masks(tmp_path / "nope").n_files == 0


def test_read_png_info(tmp_path):
    p = write_mask(tmp_path, "X", "a.svs", size=(123, 45))
    info = match.read_png_info(p)
    assert (info.width, info.height, info.bit_depth, info.color_type) == (123, 45, 8, 0)
    assert info.complete and info.is_gray8


def test_read_png_info_detects_truncated_and_non_png(tmp_path):
    p = write_mask(tmp_path, "X", "a.svs", size=(200, 200))
    cut = tmp_path / "cut.png"
    cut.write_bytes(p.read_bytes()[:-20])  # 展開の途中で止まった PNG
    info = match.read_png_info(cut)
    assert info is not None and info.width == 200 and not info.complete
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not a png at all, just some bytes" * 3)
    assert match.read_png_info(junk) is None
    assert match.read_png_info(tmp_path / "missing.png") is None


def test_read_png_info_rgb_is_not_gray8(tmp_path):
    info = match.read_png_info(write_mask(tmp_path, "X", "a.svs", size=(10, 10), mode="RGB"))
    assert info.color_type == 2 and not info.is_gray8


# --------------------------------------------------------------------------- 大きさの照合


def test_expected_mask_size():
    w, h = match.expected_mask_size(100_000, 60_000, 0.25, 1.5)
    assert w == pytest.approx(16666.67, abs=0.01) and h == pytest.approx(10000)


@pytest.mark.parametrize(
    "mw, mh, nominal",
    [
        (16667, 10000, 1.5),  # 理論値は 16666.67 × 10000
        (16687, 10009, 1.5),  # 実測の余白（最大で 39 px 程度）
        (16699, 10000, 1.5),  # 幅の許容は max(16, 16666.67 × 0.002 = 33.3) px
        (16701, 10000, None),
        (16667, 10019, 1.5),  # 高さの許容は max(16, 10000 × 0.002 = 20) px
        (16667, 10021, None),
        (16666, 9999, 1.5),
        (16627, 10000, None),
        (25000, 15000, 1.0),  # 1.0 µm/px のマスク
        (25010, 15003, 1.0),
        (20000, 12000, None),  # どちらにも合わない
        (8000, 5000, None),  # 別のスライドのマスク
    ],
)
def test_fit_mask_mpp(mw, mh, nominal):
    assert match.fit_mask_mpp(mw, mh, 100_000, 60_000, 0.25, RULE) == nominal


def test_fit_mask_mpp_only_considers_listed_mpps():
    assert match.fit_mask_mpp(25000, 15000, 100_000, 60_000, 0.25, SizeRule(mpps=(1.5,))) is None


def test_size_tolerance_has_an_absolute_floor_for_small_slides():
    # 理論値 1000 px のとき相対許容は 2 px だが，下限 16 px まで許す
    assert match.size_error(1015, 800, 3000, 2400, 0.5, 1.5, RULE) is not None
    assert match.size_error(1017, 800, 3000, 2400, 0.5, 1.5, RULE) is None


# --------------------------------------------------------------------------- スライドへの割り当て: 名前にバーコードがある


def test_exact_name_is_case_insensitive_and_checks_size(tmp_path):
    write_mask(tmp_path, "BRCA", NAME, size=(753, 502))
    idx = match.scan_masks(tmp_path)
    m = only(idx, slide(file_name=NAME.lower()))  # GDC のファイル名は小文字のこともある
    assert (m.status, m.how, m.mask_mpp) == ("ok", "exact", 1.5)
    assert only(idx, slide(w=W + 3000)).status == "size_mismatch"  # 大きさが合わない
    assert only(idx, slide(w=None, h=None, mpp=None)).status == "unchecked"  # ヘッダがなければ突き合わせない


def test_one_point_zero_micron_masks_are_accepted(tmp_path):
    write_mask(tmp_path, "GBM", NAME, size=(1128, 752))
    m = only(match.scan_masks(tmp_path), slide())
    assert (m.status, m.mask_mpp) == ("ok", 1.0)


@pytest.mark.parametrize(
    "mask_name",
    [
        f"_{BARCODE}.{UUID}.svs",
        f"{BARCODE}.{UUID} (1).svs",
        f"{BARCODE}.{UUID} QC.svs",
        f"{BARCODE}.{UUID}_.svs",
        f"{BARCODE}.svs",
        f"NCI-GDC_legacy_TCGA_TCGA-LUAD_Other_Diagnostic_image_9ce72cfc-39d3-4876-b867-8478e525b4c3_{BARCODE}.4e1e4ab7-d82d-437e-a403-5e4cc2647751.svs",
    ],
)
def test_barcode_in_an_irregular_name(tmp_path, mask_name):
    write_mask(tmp_path, "X", mask_name, size=(753, 502))
    m = only(match.scan_masks(tmp_path), slide())
    assert (m.status, m.how) == ("ok", "barcode")


def test_duplicates_across_tars_use_the_first_path(tmp_path):
    write_mask(tmp_path, "LUAD_2", NAME, size=(754, 503))
    write_mask(tmp_path, "LUAD", NAME, size=(753, 502))
    m = only(match.scan_masks(tmp_path), slide())
    assert m.file.rel.startswith("LUAD/") and m.how == "exact"


def test_several_barcode_candidates_prefer_the_one_that_fits(tmp_path):
    write_mask(tmp_path, "A", f"{BARCODE}.{UUID} (1).svs", size=(400, 300))  # 別のスライドの寸法
    write_mask(tmp_path, "B", f"{BARCODE}.{UUID} QC.svs", size=(754, 503))
    m = only(match.scan_masks(tmp_path), slide())
    assert (m.status, m.how) == ("ok", "barcode") and m.file.name.endswith("qc.svs")


def test_barcode_candidates_none_fitting_is_size_mismatch(tmp_path):
    write_mask(tmp_path, "A", f"{BARCODE}.svs", size=(400, 300))
    assert only(match.scan_masks(tmp_path), slide()).status == "size_mismatch"


def test_barcode_that_is_not_unique_needs_the_uuid(tmp_path):
    other = "11111111-2222-3333-4444-555555555555"
    write_mask(tmp_path, "A", f"{BARCODE}.{UUID} (1).svs", size=(753, 502))
    idx = match.scan_masks(tmp_path)
    twin = slide(file_name=f"{BARCODE}.{other}.svs")
    mine = slide()
    r = match.match_masks(idx, [mine, twin], RULE)
    assert r[0].status == "ok" and r[0].how == "barcode"  # UUID が名前にある方だけが受け取る
    assert r[1].status == "missing"


def test_unreadable_when_the_png_is_incomplete(tmp_path):
    p = write_mask(tmp_path, "A", NAME, size=(753, 502))
    p.write_bytes(p.read_bytes()[:-30])
    m = only(match.scan_masks(tmp_path), slide())
    assert m.status == "unreadable" and m.file is not None and not m.file.usable


def test_missing(tmp_path):
    assert only(match.scan_masks(tmp_path), slide()).status == "missing"


# --------------------------------------------------------------------------- スライドへの割り当て: 患者 ID だけの名前


def test_patient_named_mask_is_assigned_by_size(tmp_path):
    write_mask(tmp_path, "BLCA", f"{PATIENT}.svs", size=(753, 502))
    m = only(match.scan_masks(tmp_path), slide())
    assert (m.status, m.how, m.mask_mpp) == ("ok", "patient", 1.5)


def test_patient_named_masks_of_a_multi_slide_patient_follow_the_dimensions(tmp_path):
    # 枝番の順は DX の順とは限らない．大きさだけで割り当てる
    write_mask(tmp_path, "PRAD", f"{PATIENT}.svs", size=(903, 602))  # DX2 の大きさ（理論値 900 × 600）
    write_mask(tmp_path, "PRAD", f"{PATIENT} (1).svs", size=(753, 502))  # DX1 の大きさ
    s1 = slide()
    s2 = slide(file_name=f"{PATIENT}-01Z-00-DX2.{UUID}.svs", barcode=f"{PATIENT}-01Z-00-DX2", w=5400, h=3600)
    r = match.match_masks(match.scan_masks(tmp_path), [s1, s2], RULE)
    assert [x.status for x in r] == ["ok", "ok"]
    assert r[0].file.name == "tcga-3c-aali (1).svs" and r[1].file.name == "tcga-3c-aali.svs"


def test_patient_named_masks_with_the_same_size_are_ambiguous(tmp_path):
    write_mask(tmp_path, "BLCA", f"{PATIENT}.svs", size=(753, 502))
    write_mask(tmp_path, "BLCA", f"{PATIENT} (1).svs", size=(754, 502))
    m = only(match.scan_masks(tmp_path), slide())
    assert m.status == "ambiguous" and m.file is None


def test_one_patient_named_mask_for_two_slides_of_the_same_size_is_ambiguous(tmp_path):
    write_mask(tmp_path, "BLCA", f"{PATIENT}.svs", size=(753, 502))
    s1 = slide()
    s2 = slide(file_name=f"{PATIENT}-01Z-00-DX2.{UUID}.svs", barcode=f"{PATIENT}-01Z-00-DX2")
    assert [x.status for x in match.match_masks(match.scan_masks(tmp_path), [s1, s2], RULE)] == ["ambiguous", "ambiguous"]


def test_patient_named_mask_that_fits_no_slide_is_missing(tmp_path):
    write_mask(tmp_path, "BLCA", f"{PATIENT}.svs", size=(400, 300))
    assert only(match.scan_masks(tmp_path), slide()).status == "missing"


def test_patient_named_mask_cannot_be_used_without_the_slide_size(tmp_path):
    write_mask(tmp_path, "BLCA", f"{PATIENT}.svs", size=(753, 502))
    assert only(match.scan_masks(tmp_path), slide(w=None, h=None, mpp=None)).status == "missing"


def test_patient_named_mask_of_another_patient_is_ignored(tmp_path):
    write_mask(tmp_path, "BLCA", "TCGA-3C-AALJ.svs", size=(753, 502))
    assert only(match.scan_masks(tmp_path), slide()).status == "missing"


def test_barcode_named_mask_wins_over_patient_named(tmp_path):
    write_mask(tmp_path, "A", NAME, size=(753, 502))
    write_mask(tmp_path, "B", f"{PATIENT}.svs", size=(753, 502))
    assert only(match.scan_masks(tmp_path), slide()).how == "exact"
