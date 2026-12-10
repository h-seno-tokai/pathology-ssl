"""スライド一覧の作成（manifest サブコマンドの本体）．TCGA の DX スライド 1 枚 1 行の ``<work-dir>/meta/slides.parquet`` を作る．

流れ: GDC の一覧と臨床項目 → SVS ヘッダ（幅・高さ・MPP．JSON Lines にキャッシュ）→ IDC のシリーズとの対応
→ GrandQC マスクの照合 → 患者単位のホールドアウト → 除外理由．出力は

- ``meta/slides.parquet``: 1 スライド 1 行（列は ``SLIDE_COLUMNS``）
- ``meta/idc_instances.parquet``: IDC から取るスライドの DICOM インスタンス（URL つき）
- ``meta/summary.txt``，``meta/manifest.json``: 人が読む集計と，由来（GDC の Data Release，IDC の版）
- キャッシュ: ``gdc_query.json.gz``，``svs_headers.jsonl``，``tss_codes.json``，``idc_index/``

除外理由（``exclude_reason``．複数該当するときは先に挙げたもの）:
``header_failed``（SVS ヘッダを読めない），``no_mpp``，``idc_ambiguous``，``dims_mismatch``（IDC のレベル 0 の大きさが
SVS ヘッダと違う），``no_mask``（マスクがない，展開途中），``mask_ambiguous``（患者 ID だけの名前で，大きさの合うマスクが複数あって
割り当てを決められない），``mask_mismatch``（マスクの大きさが理論値から外れる）．転移・正常組織のスライドは除外しない．
マスクの照合は ``pathssl.data.masks.match``．マスクの取得・展開が進んだら ``--refresh-masks`` で通信せずに更新できる．
"""

from __future__ import annotations

import gzip
import json
import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pathssl.data.core.config import Workspace
from pathssl.data.core.files import atomic_write_bytes, atomic_write_json, atomic_write_parquet, atomic_write_text
from pathssl.data.core.log import get_logger
from pathssl.data.core.progress import human_bytes, human_duration
from pathssl.data.core.table import format_table
from pathssl.data.masks.match import MaskIndex, SizeRule, SlideKey, match_masks, scan_masks
from pathssl.data.slides import splits
from pathssl.data.sources import gdc, idc

_log = get_logger("manifest")

# slides.parquet の列と型（str は pandas 既定の文字列）
SLIDE_COLUMNS: dict[str, str] = {
    # GDC
    "slide_id": "str",  # GDC の file_id
    "slide_barcode": "str",  # TCGA-XX-XXXX-01Z-00-DX1
    "patient_id": "str",
    "project": "str",
    "file_name": "str",
    "file_size": "int64",
    "md5sum": "str",
    "sample_type_code": "str",  # 01 原発，06 転移，11 正常 など
    "sample_type": "str",
    "tss_code": "str",
    "institution": "str",
    "institution_source": "str",  # gdc / tss_table
    "primary_site": "str",
    "disease_type": "str",
    "histology": "str",
    "organ_of_origin": "str",
    "age_at_diagnosis_days": "Int64",
    "race": "str",
    # SVS ヘッダ（レベル 0）
    "header_ok": "bool",
    "header_error": "str",
    "tiff": "str",
    "width": "Int64",
    "height": "Int64",
    "compression": "Int64",
    "mpp": "float64",
    "app_mag": "float64",
    "scanscope_id": "str",
    "scan_date": "str",
    # IDC との対応と取得元
    "source": "str",  # idc / gdc（idc_ambiguous のスライドだけ空）
    "idc_status": "str",  # absent / unique / by_size / ambiguous
    "idc_n_candidates": "int64",
    "idc_series_uid": "str",
    "idc_series_uuid": "str",
    "idc_n_instances": "Int64",
    "idc_n_volume": "Int64",
    "idc_width": "Int64",
    "idc_height": "Int64",
    "idc_dims_match": "boolean",
    "idc_mpp_um": "float64",  # 参考．MPP がない SVS には IDC が 0.5 を補っているので使わない
    "download_bytes": "Int64",  # IDC は取得するインスタンスの合計，GDC は SVS のサイズ
    # GrandQC マスク
    "mask_status": "str",  # ok / unchecked / missing / ambiguous / unreadable / size_mismatch
    "mask_file": "str",  # マスクの置き場からの相対パス
    "mask_match": "str",  # exact（ファイル名）/ barcode（名前のバーコード）/ patient（患者 ID だけの名前を大きさで割り当て）
    "mask_width": "Int64",
    "mask_height": "Int64",
    "mask_mpp": "float64",  # マスクの MPP（µm/px．1.5 か 1.0）．マスクの座標 = レベル 0 の座標 × mpp / mask_mpp
    # 分割・除外
    "split": "str",  # pretrain / holdout
    "has_mpp": "bool",
    "exclude_reason": "str",  # 空なら対象
    "included": "bool",
}

EXCLUDE_REASONS = ("header_failed", "no_mpp", "idc_ambiguous", "dims_mismatch", "no_mask", "mask_ambiguous", "mask_mismatch")

INSTANCE_COLUMNS = [
    "slide_id",
    "series_uid",
    "sop_instance_uid",
    "instance_uuid",
    "instance_size",
    "kind",
    "width",
    "height",
    "pixel_spacing_um",
    "transfer_syntax",
    "download",
    "url",
]


# --------------------------------------------------------------------------- 取得元（テストで差し替える）


@dataclass
class Sources:
    """外部から取る処理．既定は実際の GDC / IDC．"""

    query: Callable[[list[str] | None], dict]  # 一覧（{"hits", "data_release"}）
    tss: Callable[[], dict]
    probe: Callable[[list[str]], dict[str, dict]]
    idc_series: Callable[[], pd.DataFrame]
    idc_instances: Callable[[set[str]], pd.DataFrame]


def live_sources(ws: Workspace) -> Sources:
    cfg = ws.cfg
    api = cfg.at("gdc.api_url")
    probe_cfg = cfg.at("gdc.probe")
    idc_dir = ws.meta / "idc_index"
    version = cfg.at("idc.version")

    def query(projects: list[str] | None) -> dict:
        release = gdc.get_data_release(api)
        result = gdc.query_dx_files(projects, api=api, page_size=int(cfg.at("gdc.query_page_size")))
        result["data_release"] = release
        return result

    def probe(file_ids: list[str]) -> dict[str, dict]:
        def fetcher(file_id: str):
            return gdc.gdc_fetcher(file_id, api=api, tries=int(probe_cfg["tries"]), timeout=float(probe_cfg["timeout_s"]))

        return gdc.probe_headers(
            file_ids,
            ws.meta / "svs_headers.jsonl",
            workers=int(probe_cfg["connections"]),
            passes=int(probe_cfg["passes"]),
            initial_read=int(probe_cfg["initial_read_bytes"]),
            max_description=int(probe_cfg["max_description_bytes"]),
            fetcher=fetcher,
        )

    return Sources(
        query=query,
        tss=lambda: gdc.fetch_tss_table(ws.meta / "tss_codes.json", url=cfg.at("gdc.tss_table_url")),
        probe=probe,
        idc_series=lambda: idc.load_tcga_series(idc_dir, version=version),
        idc_instances=lambda uids: idc.load_instances(uids, idc_dir, version=version),
    )


# --------------------------------------------------------------------------- GDC の一覧（キャッシュつき）


def normalize_projects(values: list[str] | None, program: str = "TCGA") -> list[str] | None:
    """``BRCA``，``tcga-luad``，``TCGA-LUSC,TCGA-CHOL`` のような指定を ``TCGA-BRCA`` 形式にそろえる．"""
    if not values:
        return None
    out: list[str] = []
    for chunk in values:
        for v in chunk.split(","):
            v = v.strip().upper()
            if not v:
                continue
            out.append(v if v.startswith(f"{program}-") else f"{program}-{v}")
    return sorted(set(out)) or None


def _read_query_cache(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError, EOFError):
        return None


def _hit_project(hit: dict) -> str | None:
    cases = hit.get("cases") or []
    return ((cases[0] if cases else {}).get("project") or {}).get("project_id")


def load_query(ws: Workspace, projects: list[str] | None, refresh: bool, sources: Sources) -> dict:
    """GDC の一覧．``meta/gdc_query.json.gz`` が今回の対象を含んでいればそれを使い，なければ問い合わせて保存する．"""
    cache_path = ws.meta / "gdc_query.json.gz"
    cached = None if refresh else _read_query_cache(cache_path)
    if cached is not None:
        covers = cached.get("projects") is None or (projects is not None and set(projects) <= set(cached["projects"]))
        if covers:
            hits = cached["hits"]
            if projects is not None:
                hits = [h for h in hits if _hit_project(h) in set(projects)]
            _log.info("GDC の一覧はキャッシュを使う（%s，%d 件中 %d 件）", cached.get("data_release"), len(cached["hits"]), len(hits))
            return {**cached, "hits": hits}
    _log.info("GDC に問い合わせる（対象 %s）", "全プロジェクト" if projects is None else ",".join(projects))
    result = sources.query(projects)
    record = {
        "data_release": result.get("data_release", "unknown"),
        "queried_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "projects": projects,
        "total": result["total"] if "total" in result else len(result["hits"]),
        "hits": result["hits"],
    }
    atomic_write_bytes(cache_path, gzip.compress(json.dumps(record, ensure_ascii=False).encode("utf-8"), compresslevel=6))
    return record


# --------------------------------------------------------------------------- 表の組み立て


def build_base_frame(hits: list[dict], tss_table: dict) -> pd.DataFrame:
    """GDC の一覧からスライド 1 枚 1 行の表を作る（バーコード由来の列と施設を含む）．"""
    rows = []
    n_bad_barcode = n_patient_mismatch = n_multi_case = 0
    for hit in hits:
        r = gdc.flatten_hit(hit)
        n_multi_case += r["n_cases"] != 1
        barcode = gdc.barcode_from_file_name(r["file_name"])
        try:
            bc = gdc.parse_slide_barcode(barcode)
        except ValueError:
            bc = None
            n_bad_barcode += 1
        if bc is not None:
            if r["patient_id"] is None:
                r["patient_id"] = bc.patient_id
            elif r["patient_id"] != bc.patient_id:
                n_patient_mismatch += 1
        tss_code = bc.tss_code if bc else r["tss_code_gdc"]
        institution = r["tss_name_gdc"]
        source = "gdc" if institution else ""
        if not institution and tss_code and tss_code in tss_table:
            institution = tss_table[tss_code]["source_site"] or None
            source = "tss_table" if institution else ""
        code = bc.sample_type_code if bc else None
        rows.append(
            {
                "slide_id": r["slide_id"],
                "slide_barcode": barcode,
                "patient_id": r["patient_id"],
                "project": r["project"],
                "file_name": r["file_name"],
                "file_size": r["file_size"],
                "md5sum": r["md5sum"],
                "sample_type_code": code,
                "sample_type": gdc.SAMPLE_TYPES.get(code) if code else None,
                "tss_code": tss_code,
                "institution": institution,
                "institution_source": source,
                "primary_site": r["primary_site"],
                "disease_type": r["disease_type"],
                "histology": r["histology"],
                "organ_of_origin": r["organ_of_origin"],
                "age_at_diagnosis_days": r["age_at_diagnosis_days"],
                "race": r["race"],
            }
        )
    if n_multi_case:
        _log.warning("症例が 1 つでないスライドが %d 枚ある（最初の症例を使う）", n_multi_case)
    if n_bad_barcode:
        _log.warning("TCGA のバーコードとして読めないスライドが %d 枚ある", n_bad_barcode)
    if n_patient_mismatch:
        _log.warning("GDC の患者 ID とバーコードの患者部分が違うスライドが %d 枚ある（GDC の値を使う）", n_patient_mismatch)
    df = pd.DataFrame(rows)
    missing = [c for c in ("project", "patient_id") if df[c].isna().any()]
    if missing:
        raise RuntimeError(f"{missing} が欠けているスライドがある．患者単位の分割ができない")
    return df.sort_values("slide_barcode", kind="stable").reset_index(drop=True)


def merge_headers(df: pd.DataFrame, records: dict[str, dict]) -> pd.DataFrame:
    """SVS ヘッダの結果（``probe_headers`` の戻り値）を列にする．読めなかったスライドは ``header_ok`` が偽．"""
    keys = ("tiff", "width", "height", "compression", "mpp", "app_mag", "scanscope_id", "scan_date")
    cols: dict[str, list] = {k: [] for k in keys}
    ok_list: list[bool] = []
    errors: list[str | None] = []
    for sid in df["slide_id"]:
        rec = records.get(sid) or {"ok": False, "error": "not probed"}
        ok = bool(rec.get("ok"))
        ok_list.append(ok)
        errors.append(None if ok else rec.get("error"))
        for k in keys:
            cols[k].append(rec.get(k) if ok else None)
    out = df.copy()
    out["header_ok"] = ok_list
    out["header_error"] = errors
    for k in ("width", "height", "compression"):
        out[k] = pd.array(cols[k], dtype="Int64")
    for k in ("mpp", "app_mag"):
        out[k] = pd.array([float("nan") if v is None else float(v) for v in cols[k]], dtype="float64")
    for k in ("tiff", "scanscope_id", "scan_date"):
        out[k] = cols[k]
    return out


def _nullable_int(value: Any) -> Any:
    return pd.NA if value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA else int(value)


def merge_idc(df: pd.DataFrame, series: pd.DataFrame, instances_fn: Callable[[set[str]], pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """IDC のシリーズを対応づけ，取得元（idc / gdc）と取得バイト数を決める．戻り値は (スライド表, インスタンス表)．"""
    groups = idc.group_series_by_barcode(series)
    choices = []
    for bc, w, h in zip(df["slide_barcode"], df["width"], df["height"]):
        choices.append(idc.choose_series(groups.get(bc, []), None if pd.isna(w) else int(w), None if pd.isna(h) else int(h)))
    chosen = {c.series["series_uid"] for c in choices if c.series is not None}
    instances = instances_fn(chosen)
    agg = idc.series_aggregates(instances).set_index("series_uid") if len(instances) else pd.DataFrame()

    cols: dict[str, list] = {
        k: []
        for k in (
            "source",
            "idc_status",
            "idc_n_candidates",
            "idc_series_uid",
            "idc_series_uuid",
            "idc_n_instances",
            "idc_n_volume",
            "idc_width",
            "idc_height",
            "idc_dims_match",
            "idc_mpp_um",
            "download_bytes",
        )
    }
    n_no_instances = 0
    for ch, size in zip(choices, df["file_size"]):
        s = ch.series
        use_idc = s is not None
        a = None
        if use_idc:
            uid = s["series_uid"]
            a = agg.loc[uid] if len(agg) and uid in agg.index else None
            if a is None or int(a["n_volume"]) == 0:
                n_no_instances += 1
                use_idc = False
        cols["idc_status"].append(ch.status)
        cols["idc_n_candidates"].append(ch.n_candidates)
        if use_idc:
            cols["source"].append("idc")
            cols["idc_series_uid"].append(s["series_uid"])
            cols["idc_series_uuid"].append(s["series_uuid"])
            cols["idc_n_instances"].append(int(a["n_instances"]))
            cols["idc_n_volume"].append(int(a["n_volume"]))
            cols["idc_width"].append(_nullable_int(s["width"]))
            cols["idc_height"].append(_nullable_int(s["height"]))
            cols["idc_dims_match"].append(pd.NA if ch.dims_match is None else bool(ch.dims_match))
            cols["idc_mpp_um"].append(float(a["l0_pixel_spacing_um"]))
            cols["download_bytes"].append(int(a["volume_bytes"]))
        else:
            # IDC にない（GDC の SVS から取る）か，シリーズを 1 つに決められない（idc_ambiguous で除外．取得元は空）
            ambiguous = ch.status == "ambiguous"
            cols["source"].append("" if ambiguous else "gdc")
            cols["idc_series_uid"].append(None)
            cols["idc_series_uuid"].append(None)
            for k in ("idc_n_instances", "idc_n_volume", "idc_width", "idc_height", "idc_dims_match"):
                cols[k].append(pd.NA)
            cols["idc_mpp_um"].append(float("nan"))
            cols["download_bytes"].append(pd.NA if ambiguous else int(size))
    if n_no_instances:
        _log.warning("IDC のシリーズはあるが取得できるインスタンスがないスライドが %d 枚ある（GDC から取る）", n_no_instances)
    out = df.copy()
    for k, v in cols.items():
        if k in ("idc_n_instances", "idc_n_volume", "idc_width", "idc_height", "download_bytes"):
            out[k] = pd.array(v, dtype="Int64")
        elif k == "idc_dims_match":
            out[k] = pd.array(v, dtype="boolean")
        elif k == "idc_mpp_um":
            out[k] = pd.array(v, dtype="float64")
        else:
            out[k] = v

    # IDC から取るスライドのインスタンス表（URL つき）
    uid_to_slide = {
        u: sid for u, sid, src in zip(out["idc_series_uid"], out["slide_id"], out["source"]) if src == "idc" and u is not None
    }
    inst = instances[instances["series_uid"].isin(uid_to_slide)].copy() if len(instances) else instances.copy()
    if len(inst):
        series_uuid = {u: v for u, v in zip(out["idc_series_uid"], out["idc_series_uuid"]) if u is not None}
        inst.insert(0, "slide_id", inst["series_uid"].map(uid_to_slide))
        inst["download"] = inst["kind"] == "volume"
        inst["url"] = [idc.instance_url(series_uuid[s], i) for s, i in zip(inst["series_uid"], inst["instance_uuid"])]
        inst = inst[INSTANCE_COLUMNS].sort_values(["slide_id", "width", "sop_instance_uid"], ascending=[True, False, True]).reset_index(drop=True)
    else:
        inst = pd.DataFrame(columns=INSTANCE_COLUMNS)
    return out, inst


def mask_rule(cfg: Any) -> SizeRule:
    return SizeRule(
        mpps=tuple(float(x) for x in cfg.at("masks.mpps")),
        tolerance_px=int(cfg.at("masks.size_tolerance_px")),
        tolerance_rel=float(cfg.at("masks.size_tolerance_rel")),
    )


def apply_masks(df: pd.DataFrame, index: MaskIndex, cfg: Any) -> pd.DataFrame:
    """マスクを探して大きさを照合し，``mask_*`` 列を（再）計算する．ヘッダや IDC の列には触れない．"""
    keys = []
    for rec in df.itertuples(index=False):
        sized = bool(rec.header_ok and rec.has_mpp)
        keys.append(
            SlideKey(
                file_name=rec.file_name,
                barcode=rec.slide_barcode,
                patient_id=rec.patient_id,
                width=int(rec.width) if sized else None,
                height=int(rec.height) if sized else None,
                mpp=float(rec.mpp) if sized else None,
            )
        )
    matches = match_masks(index, keys, mask_rule(cfg))
    out = df.copy()
    out["mask_status"] = [m.status for m in matches]
    out["mask_file"] = [m.file.rel if m.file else None for m in matches]
    out["mask_match"] = [m.how or None for m in matches]
    readable = [m.file is not None and m.file.usable for m in matches]
    out["mask_width"] = pd.array([m.file.width if ok else pd.NA for m, ok in zip(matches, readable)], dtype="Int64")
    out["mask_height"] = pd.array([m.file.height if ok else pd.NA for m, ok in zip(matches, readable)], dtype="Int64")
    out["mask_mpp"] = pd.array([float("nan") if m.mask_mpp is None else m.mask_mpp for m in matches], dtype="float64")
    return out


def apply_splits(df: pd.DataFrame, cfg: Any) -> pd.DataFrame:
    """プロジェクトごとの患者単位ホールドアウト（スライドの除外状況には依らない）．"""
    h = cfg.at("holdout")
    mapping = splits.assign_splits(
        zip(df["project"], df["patient_id"]), fraction=float(h["fraction"]), min_patients=int(h["min_patients"]), salt=str(h["salt"])
    )
    out = df.copy()
    out["split"] = [mapping[(p, q)] for p, q in zip(out["project"], out["patient_id"])]
    return out


def apply_exclusions(df: pd.DataFrame) -> pd.DataFrame:
    """``has_mpp``，``exclude_reason``，``included`` を計算する．優先順位は ``EXCLUDE_REASONS`` の順．"""
    out = df.copy()
    has_mpp = out["header_ok"].astype(bool) & out["mpp"].notna() & (out["mpp"] > 0)
    out["has_mpp"] = has_mpp.astype(bool)
    reason = pd.Series("", index=out.index, dtype="str")
    # 優先順位の低いものから上書きしていく
    reason[out["mask_status"] == "size_mismatch"] = "mask_mismatch"
    reason[out["mask_status"].isin(["missing", "unreadable"])] = "no_mask"
    reason[out["mask_status"] == "ambiguous"] = "mask_ambiguous"
    dims_bad = out["idc_dims_match"].astype("boolean").eq(False).fillna(False).astype(bool)
    reason[(out["source"] == "idc") & dims_bad] = "dims_mismatch"
    reason[out["idc_status"] == "ambiguous"] = "idc_ambiguous"
    reason[~out["has_mpp"] & out["header_ok"].astype(bool)] = "no_mpp"
    reason[~out["header_ok"].astype(bool)] = "header_failed"
    out["exclude_reason"] = reason
    out["included"] = reason == ""
    return out


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    """列の順序と型をそろえる．"""
    missing = [c for c in SLIDE_COLUMNS if c not in df.columns]
    if missing:
        raise RuntimeError(f"slides 表に列がない: {missing}")
    out = df[list(SLIDE_COLUMNS)].copy()
    for col, dtype in SLIDE_COLUMNS.items():
        if dtype == "Int64":
            out[col] = pd.array(pd.to_numeric(out[col], errors="coerce"), dtype="Int64")
        elif dtype == "boolean":
            out[col] = pd.array(out[col], dtype="boolean")
        elif dtype == "str":
            out[col] = out[col].astype("str")
        else:
            out[col] = out[col].astype(dtype)
    return out.sort_values("slide_barcode", kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- 集計（人が読む要約）


def _pct(n: int, d: int) -> str:
    return f"{100.0 * n / d:.1f}%" if d else "-"


def _quantiles(values: pd.Series, digits: int = 0, qs=(0, 0.5, 0.99, 1)) -> str:
    v = values.dropna()
    if not len(v):
        return "-"
    return " / ".join(f"{v.quantile(q):.{digits}f}" for q in qs)


def build_summary(df: pd.DataFrame, cfg: Any, info: dict, index: MaskIndex | None = None) -> str:
    """マニフェストの人が読む要約（プロジェクト別の件数，除外理由，分割，IDC の網羅，MPP，取得量，マスク）．"""
    L: list[str] = []
    n = len(df)
    inc = df[df["included"]]
    L.append("TCGA DX マニフェスト")
    L.append(f"  作成: {info.get('created_at', '')}")
    L.append(f"  GDC: {info.get('gdc_data_release', '')}（問い合わせ {info.get('gdc_queried_at', '')}）")
    L.append(f"  IDC: v{info.get('idc_version', '')}")
    L.append(f"  対象プロジェクト: {df['project'].nunique()}" + (f"（指定 {', '.join(info['projects'])}）" if info.get("projects") else "（全部）"))
    L.append(f"  スライド {n:,} 枚，患者 {df['patient_id'].nunique():,} 人，対象（除外なし）{len(inc):,} 枚（{_pct(len(inc), n)}）")
    L.append("")

    # プロジェクト別
    L.append("[1] プロジェクト別（スライド数）")
    reasons = list(EXCLUDE_REASONS)
    rows = []
    for proj, g in df.groupby("project", sort=True):
        c = Counter(g["exclude_reason"])
        rows.append(
            [proj, len(g), int(g["included"].sum()), int((g["split"] == "holdout").sum()), g["patient_id"].nunique(), int((g["source"] == "gdc").sum())]
            + [c.get(r, 0) for r in reasons]
        )
    total = ["合計", n, int(df["included"].sum()), int((df["split"] == "holdout").sum()), df["patient_id"].nunique(), int((df["source"] == "gdc").sum())]
    total += [int((df["exclude_reason"] == r).sum()) for r in reasons]
    L.append(format_table(["project", "slides", "included", "holdout", "patients", "gdc_src"] + reasons, rows, total=total))
    L.append("")

    # 除外理由
    L.append("[2] 除外理由（複数該当のときは優先順位の高い 1 つ）")
    c = Counter(df["exclude_reason"])
    for r in reasons:
        L.append(f"  {r:<14} {c.get(r, 0):>6}")
    L.append(f"  {'(対象)':<14} {c.get('', 0):>6}")
    L.append(f"  参考（独立に数えた件数）: MPP なし {int((~df['has_mpp']).sum())}，マスクなし {int(df['mask_status'].isin(['missing', 'ambiguous', 'unreadable']).sum())}，"
             f"マスクの大きさ不一致 {int((df['mask_status'] == 'size_mismatch').sum())}")
    L.append("")

    # 分割
    L.append("[3] 分割（患者単位ホールドアウト）")
    sp_rows = []
    for name in (splits.PRETRAIN, splits.HOLDOUT):
        g = df[df["split"] == name]
        gi = g[g["included"]]
        sp_rows.append([name, g["patient_id"].nunique(), len(g), len(gi)])
    L.append(format_table(["split", "patients", "slides", "included"], sp_rows))
    h = cfg.at("holdout")
    L.append(f"  規則: 各プロジェクトの患者の {float(h['fraction']):.0%}（四捨五入，最低 {int(h['min_patients'])} 人），ソルト {h['salt']}")
    L.append("")

    # IDC
    in_idc = df[df["source"] == "idc"]
    L.append("[4] IDC の網羅")
    n_undecided = int((df["source"] == "").sum())
    L.append(
        f"  IDC から取る: {len(in_idc):,} 枚（{_pct(len(in_idc), n)}），GDC の SVS から取る: {int((df['source'] == 'gdc').sum()):,} 枚"
        + (f"，取得元が決まらない: {n_undecided} 枚" if n_undecided else "")
    )
    gdc_by_proj = Counter(df.loc[df["source"] == "gdc", "project"])
    if gdc_by_proj:
        L.append("  GDC から取るスライドのプロジェクト: " + ", ".join(f"{k} {v}" for k, v in sorted(gdc_by_proj.items())))
    st = Counter(df["idc_status"])
    L.append("  対応の種類: " + ", ".join(f"{k} {st.get(k, 0)}" for k in ("unique", "by_size", "ambiguous", "absent")))
    dm = df["idc_dims_match"]
    L.append(f"  レベル 0 の大きさが SVS ヘッダと一致 {int((dm == True).sum())}，不一致 {int((dm == False).sum())}，不明 {int(dm.isna().sum())}")  # noqa: E712
    both = in_idc[in_idc["has_mpp"] & in_idc["idc_mpp_um"].notna()]
    if len(both):
        rel = (both["idc_mpp_um"] - both["mpp"]).abs() / both["mpp"]
        L.append(f"  MPP の突き合わせ（SVS ヘッダと IDC のレベル 0）: 2% 超の差 {int((rel > 0.02).sum())} 枚 / {len(both)} 枚")
    nm = in_idc[~in_idc["has_mpp"] & in_idc["idc_mpp_um"].notna()]
    if len(nm):
        vc = Counter(nm["idc_mpp_um"].round(3))
        L.append("  MPP のない SVS に IDC が補っている値（使わない）: " + ", ".join(f"{k} が {v} 枚" for k, v in vc.most_common(3)))
    L.append("")

    # MPP
    L.append("[5] MPP（対象のスライド）")
    m = inc["mpp"]
    if len(m):
        cls = Counter(np.where(m <= 0.30, "<=0.30（40x 級）", np.where(m <= 0.60, "0.30-0.60（20x 級）", ">0.60")))
        L.append("  " + ", ".join(f"{k} {v}" for k, v in sorted(cls.items())))
        L.append(f"  MPP の最小 / 中央値 / 最大: {m.min():.4f} / {m.median():.4f} / {m.max():.4f}")
        tol = float(cfg.at("tiles.upsample_tolerance"))
        avail = []
        for code, t in cfg.targets:
            k = int((m <= t * tol).sum())
            avail.append(f"{code}（{t} µm/px）{k:,} 枚")
        L.append("  拡大なしで作れる倍率: " + "，".join(avail))
    comp = Counter(df.loc[df["header_ok"], "compression"].map(lambda x: "なし" if pd.isna(x) else {7: "JPEG", 33003: "JPEG 2000 (YCC)", 33005: "JPEG 2000 (RGB)"}.get(int(x), str(int(x)))))
    L.append("  圧縮方式（全スライド）: " + ", ".join(f"{k} {v}" for k, v in comp.most_common()))
    L.append("")

    # 取得量
    L.append("[6] 取得量（対象のスライド）")
    for src in ("idc", "gdc"):
        g = inc[inc["source"] == src]
        L.append(f"  {src}: {len(g):,} 枚，{human_bytes(g['download_bytes'].sum() if len(g) else 0)}")
    L.append(f"  合計 {human_bytes(inc['download_bytes'].sum() if len(inc) else 0)}（バッチ {human_bytes(float(cfg.at('batching.batch_bytes')))} 単位なら約 "
             f"{math.ceil(inc['download_bytes'].sum() / float(cfg.at('batching.batch_bytes'))) if len(inc) else 0} バッチ）")
    L.append("")

    # サンプル種別
    L.append("[7] サンプル種別・スライド番号（バーコード）")
    sc = Counter(zip(df["sample_type_code"], df["sample_type"]))
    L.append("  " + ", ".join(f"{k[0]} {k[1]}: {v}" for k, v in sorted(sc.items(), key=lambda kv: -kv[1])))
    nums = Counter(df["slide_barcode"].str.extract(r"-([A-Za-z]+\d*)$", expand=False).fillna("?"))
    L.append("  スライド番号: " + ", ".join(f"{k} {v}" for k, v in sorted(nums.items())))
    L.append("")

    # 施設・組織型の欠損
    L.append("[8] 臨床項目の欠損")
    for col in ("institution", "histology", "organ_of_origin", "age_at_diagnosis_days", "race", "primary_site", "disease_type"):
        L.append(f"  {col:<22} 欠損 {int(df[col].isna().sum()):>5}（{_pct(int(df[col].isna().sum()), n)}）")
    L.append(f"  施設名の出所: GDC {int((df['institution_source'] == 'gdc').sum())}，TSS コード表 {int((df['institution_source'] == 'tss_table').sum())}")
    L.append("")

    # マスク
    L.append("[9] GrandQC マスク")
    if index is not None:
        L.append(f"  置き場にある PNG: {index.n_files:,} 個（名前 {index.n_names:,} 種）")
    ms = Counter(df["mask_status"])
    L.append("  スライドごとの状態: " + ", ".join(f"{k} {ms.get(k, 0)}" for k in ("ok", "unchecked", "missing", "ambiguous", "unreadable", "size_mismatch")))
    mm = Counter(df["mask_match"].dropna())
    L.append("  割り当ての種類: " + ", ".join(f"{k} {mm.get(k, 0)}" for k in ("exact", "barcode", "patient")))
    have = df[df["mask_mpp"].notna()]
    if len(have):
        for mpp_value, g in sorted(have.groupby("mask_mpp"), key=lambda kv: -kv[0]):
            by_proj = Counter(g["project"])
            L.append(f"  マスクの MPP {mpp_value:.1f} µm/px: {len(g):,} 枚（" + ", ".join(f"{k.removeprefix('TCGA-')} {v}" for k, v in sorted(by_proj.items())) + "）")
        ew = have["width"].astype(float) * have["mpp"] / have["mask_mpp"]
        eh = have["height"].astype(float) * have["mpp"] / have["mask_mpp"]
        dw = have["mask_width"].astype(float) - ew
        dh = have["mask_height"].astype(float) - eh
        L.append(f"  マスクの大きさ − 理論値の最小 / 中央値 / 99% / 最大 [px]: 幅 {_quantiles(dw, 1)}，高さ {_quantiles(dh, 1)}")
        L.append(f"  同・相対（最大の絶対値）: 幅 {(dw / ew).abs().max():.4%}，高さ {(dh / eh).abs().max():.4%}")
    L.append("  注: no_mask はマスクの取得・展開が終わるまでの暫定値（manifest --refresh-masks で更新）")
    L.append("")
    return "\n".join(L)


def write_outputs(ws: Workspace, df: pd.DataFrame, instances: pd.DataFrame | None, info: dict, index: MaskIndex | None) -> str:
    """slides.parquet（と instances）・summary.txt・manifest.json を原子的に書き，要約の文字列を返す．"""
    atomic_write_parquet(df, ws.slides_parquet)
    if instances is not None:
        atomic_write_parquet(instances, ws.idc_instances_parquet)
    summary = build_summary(df, ws.cfg, info, index)
    atomic_write_text(ws.meta / "summary.txt", summary + "\n")
    counts = Counter(df["exclude_reason"])
    manifest_info = dict(info)
    manifest_info.update(
        {
            "n_slides": int(len(df)),
            "n_patients": int(df["patient_id"].nunique()),
            "n_included": int(df["included"].sum()),
            "exclusions": {r: int(counts.get(r, 0)) for r in EXCLUDE_REASONS},
            "n_idc": int((df["source"] == "idc").sum()),
            "n_gdc": int((df["source"] == "gdc").sum()),
        }
    )
    atomic_write_json(ws.meta / "manifest.json", manifest_info)
    return summary


# --------------------------------------------------------------------------- 作成・更新


def build_manifest(
    ws: Workspace, *, projects: list[str] | None = None, refresh_gdc: bool = False, sources: Sources | None = None
) -> pd.DataFrame:
    """マニフェストを（再）構築して ``ws.meta`` に書く．ヘッダ・IDC・GDC の一覧はキャッシュがあれば通信しない．"""
    t0 = time.time()
    sources = sources or live_sources(ws)
    cfg = ws.cfg
    query = load_query(ws, projects, refresh_gdc, sources)
    hits = query["hits"]
    if not hits:
        raise SystemExit("対象のスライドが 0 枚（--projects の綴りを確認する）")
    if projects:
        absent = sorted(set(projects) - {_hit_project(h) for h in hits})
        if absent:
            _log.warning("DX スライドが 1 枚もないプロジェクト指定: %s", ", ".join(absent))
    tss = sources.tss()
    df = build_base_frame(hits, tss)
    dup = int(df["slide_barcode"].duplicated().sum())
    if dup:
        _log.warning("バーコードが重複しているスライドが %d 枚ある（マスクはファイル名の完全一致だけを使う）", dup)
    _log.info("スライド %d 枚，患者 %d 人，プロジェクト %d", len(df), df["patient_id"].nunique(), df["project"].nunique())

    records = sources.probe(df["slide_id"].tolist())
    df = merge_headers(df, records)
    n_fail = int((~df["header_ok"]).sum())
    if n_fail:
        _log.warning("SVS ヘッダを読めなかったスライドが %d 枚ある（header_failed．再実行で再試行する）", n_fail)

    series = sources.idc_series()
    df, instances = merge_idc(df, series, sources.idc_instances)
    index = scan_masks(ws.masks_dir)
    _log.info("マスク: %d 個（名前 %d 種）を %s で検出", index.n_files, index.n_names, "マスクの置き場")
    df["has_mpp"] = df["header_ok"].astype(bool) & df["mpp"].notna() & (df["mpp"] > 0)
    df = apply_masks(df, index, cfg)
    df = apply_splits(df, cfg)
    df = apply_exclusions(df)
    df = finalize(df)

    info = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gdc_data_release": query.get("data_release"),
        "gdc_queried_at": query.get("queried_at"),
        "idc_version": cfg.at("idc.version"),
        "projects": projects,
        "elapsed_s": round(time.time() - t0, 1),
    }
    summary = write_outputs(ws, df, instances, info, index)
    _log.info("マニフェストを書いた: %s（%s）", ws.slides_parquet, human_duration(time.time() - t0))
    print(summary)
    return df


def refresh_masks(ws: Workspace, index: MaskIndex | None = None, *, quiet: bool = False) -> pd.DataFrame:
    """既存の ``slides.parquet`` のマスクの検査と除外理由だけを更新する（通信もヘッダの読み直しもしない）．

    ``index`` を渡すと，置き場を数え直さずにそれを使う．``quiet`` が真なら要約を標準出力に出さない．
    """
    if not ws.slides_parquet.exists():
        raise SystemExit(f"{ws.slides_parquet} がない．先に manifest を実行する")
    df = pd.read_parquet(ws.slides_parquet)
    if index is None:
        index = scan_masks(ws.masks_dir)
    before = Counter(df["exclude_reason"])
    df = apply_masks(df, index, ws.cfg)
    df = apply_exclusions(df)
    df = finalize(df)
    after = Counter(df["exclude_reason"])
    info: dict[str, Any] = {}
    manifest_json = ws.meta / "manifest.json"
    if manifest_json.exists():
        info = json.loads(manifest_json.read_text(encoding="utf-8"))
    info["masks_refreshed_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary = write_outputs(ws, df, None, info, index)
    _log.info("マスクを更新した: マスクあり %d 個（名前 %d 種）", index.n_files, index.n_names)
    for r in ("no_mask", "mask_ambiguous", "mask_mismatch", ""):
        if before.get(r, 0) != after.get(r, 0):
            _log.info("  %s: %d → %d", r or "(対象)", before.get(r, 0), after.get(r, 0))
    if not quiet:
        print(summary)
    return df
