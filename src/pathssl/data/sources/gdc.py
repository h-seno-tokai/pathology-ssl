"""GDC（Genomic Data Commons）からスライドの一覧・臨床メタデータ・SVS ヘッダを取る．

- ``query_dx_files``: TCGA 診断スライド（DX，SVS，公開）の一覧と臨床項目
- ``parse_slide_barcode``: TCGA のバーコードの分解
- ``fetch_tss_table`` / ``parse_tss_table``: 組織提供施設（TSS）コード表
- ``probe_headers``: SVS の先頭だけを Range 要求で読み，幅・高さ・MPP などを JSON Lines に溜める

SVS は Aperio の TIFF（古典 TIFF か BigTIFF）で，レベル 0 が先頭の IFD にある．
倍率は AppMag ではなく MPP から決める（AppMag は信用できない）．
"""

from __future__ import annotations

import json
import math
import re
import struct
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from pathssl.data.core import net
from pathssl.data.core.files import JsonlCache, atomic_write_json
from pathssl.data.core.log import get_logger
from pathssl.data.core.progress import human_duration

GDC_API = "https://api.gdc.cancer.gov"
TSS_TABLE_URL = "https://gdc.cancer.gov/resources-tcga-users/tcga-code-tables/tissue-source-site-codes"

# files エンドポイントに要求する項目
FILE_FIELDS = (
    "file_id",
    "file_name",
    "md5sum",
    "file_size",
    "cases.submitter_id",
    "cases.project.project_id",
    "cases.primary_site",
    "cases.disease_type",
    "cases.tissue_source_site.code",
    "cases.tissue_source_site.name",
    "cases.diagnoses.primary_diagnosis",
    "cases.diagnoses.tissue_or_organ_of_origin",
    "cases.diagnoses.age_at_diagnosis",
    "cases.demographic.race",
)

# 値が入っていないことを表す文字列（小文字で比較する）
MISSING_STRINGS = frozenset({"", "not reported", "unknown", "--", "not allowed to collect", "none", "null", "nan"})

# TCGA のサンプル種別コード（バーコードの 4 番目の項目の先頭 2 桁）
SAMPLE_TYPES = {
    "01": "Primary Solid Tumor",
    "02": "Recurrent Solid Tumor",
    "03": "Primary Blood Derived Cancer - Peripheral Blood",
    "04": "Recurrent Blood Derived Cancer - Bone Marrow",
    "05": "Additional - New Primary",
    "06": "Metastatic",
    "07": "Additional Metastatic",
    "08": "Human Tumor Original Cells",
    "09": "Primary Blood Derived Cancer - Bone Marrow",
    "10": "Blood Derived Normal",
    "11": "Solid Tissue Normal",
    "12": "Buccal Cell Normal",
    "13": "EBV Immortalized Normal",
    "14": "Bone Marrow Normal",
    "20": "Control Analyte",
    "40": "Recurrent Blood Derived Cancer - Peripheral Blood",
    "50": "Cell Lines",
    "60": "Primary Xenograft Tissue",
    "61": "Cell Line Derived Xenograft Tissue",
}

_log = get_logger("gdc")


# --------------------------------------------------------------------------- 欠損値・バーコード


def is_missing(value: Any) -> bool:
    """None，NaN，欠損を表す文字列（"Not Reported"，"unknown"，"--" など）なら True．"""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str):
        return value.strip().lower() in MISSING_STRINGS
    return False


def first_valid(values: Iterable[Any]) -> Any:
    """欠損でない最初の値（なければ None）．文字列は前後の空白を除いて返す．"""
    for v in values:
        if not is_missing(v):
            return v.strip() if isinstance(v, str) else v
    return None


def clean_str(value: Any) -> str | None:
    return None if is_missing(value) else str(value).strip()


@dataclass(frozen=True)
class SlideBarcode:
    """``TCGA-XX-XXXX-01Z-00-DX1`` の分解．"""

    barcode: str
    patient_id: str  # TCGA-XX-XXXX
    tss_code: str  # XX（患者バーコードの 2 番目の項目）
    sample_type_code: str  # 01
    vial: str  # Z
    portion: str  # 00
    slide: str  # DX1


_BARCODE = re.compile(
    r"^(?P<project>[A-Za-z0-9]+)-(?P<tss>[A-Za-z0-9]{2})-(?P<participant>[A-Za-z0-9]{4})"
    r"-(?P<sample>\d{2})(?P<vial>[A-Za-z])-(?P<portion>\d{2})-(?P<slide>[A-Za-z0-9]+)$"
)


def barcode_from_file_name(file_name: str) -> str:
    """GDC のファイル名（``<バーコード>.<UUID>.svs``）から最初の ``.`` より前を取り出す．"""
    return file_name.split(".", 1)[0]


def parse_slide_barcode(barcode: str) -> SlideBarcode:
    m = _BARCODE.match(barcode)
    if not m:
        raise ValueError(f"not a TCGA slide barcode: {barcode!r}")
    return SlideBarcode(
        barcode=barcode,
        patient_id=f"{m['project']}-{m['tss']}-{m['participant']}",
        tss_code=m["tss"],
        sample_type_code=m["sample"],
        vial=m["vial"],
        portion=m["portion"],
        slide=m["slide"],
    )


# --------------------------------------------------------------------------- 一覧の取得


def build_filters(projects: Iterable[str] | None = None, *, program: str = "TCGA") -> dict:
    """TCGA の公開 DX（Diagnostic Slide，Slide Image，SVS）を選ぶフィルタ．``projects`` で絞れる．"""
    content = [
        {"op": "in", "content": {"field": "cases.project.program.name", "value": [program]}},
        {"op": "in", "content": {"field": "data_type", "value": ["Slide Image"]}},
        {"op": "in", "content": {"field": "experimental_strategy", "value": ["Diagnostic Slide"]}},
        {"op": "in", "content": {"field": "data_format", "value": ["SVS"]}},
        {"op": "in", "content": {"field": "access", "value": ["open"]}},
    ]
    if projects:
        content.append({"op": "in", "content": {"field": "cases.project.project_id", "value": sorted(projects)}})
    return {"op": "and", "content": content}


def get_data_release(api: str = GDC_API) -> str:
    """GDC の Data Release の表記（例 ``Data Release 46.0 - ...``）．"""
    status = net.get_json(f"{api}/status")
    return str(status.get("data_release", "unknown"))


def query_dx_files(
    projects: Iterable[str] | None = None,
    *,
    api: str = GDC_API,
    page_size: int = 3000,
    post: Callable[..., Any] = net.post_json,
) -> dict:
    """DX の一覧を取る．戻り値は ``{"hits": [...], "total": n, "filters": {...}}``．

    ``from``/``size`` で分けて取り，件数が ``pagination.total`` に一致することを確かめる．
    """
    filters = build_filters(projects)
    hits: list[dict] = []
    total = None
    offset = 0
    while True:
        payload = {
            "filters": filters,
            "fields": ",".join(FILE_FIELDS),
            "size": page_size,
            "from": offset,
            "sort": "file_name:asc",
            "format": "json",
        }
        resp = post(f"{api}/files", payload, timeout=180)
        data = resp["data"]
        page = data["hits"]
        total = int(data["pagination"]["total"])
        hits.extend(page)
        offset += len(page)
        if not page or offset >= total:
            break
    if len(hits) != total:
        raise RuntimeError(f"GDC returned {len(hits)} files but pagination.total is {total}")
    ids = {h["file_id"] for h in hits}
    if len(ids) != len(hits):
        raise RuntimeError("GDC returned duplicate file_id values")
    return {"hits": hits, "total": total, "filters": filters}


def flatten_hit(hit: dict) -> dict:
    """GDC の 1 件（入れ子）をマニフェストの 1 行（平らな辞書）にする．欠損は None．

    組織型は「最初に欠損でない primary_diagnosis」，由来臓器と診断時年齢も同様に診断のリスト全体から選ぶ．
    """
    cases = hit.get("cases") or []
    case = cases[0] if cases else {}
    diagnoses = case.get("diagnoses") or []
    tss = case.get("tissue_source_site") or {}
    return {
        "slide_id": hit.get("file_id") or hit.get("id"),
        "file_name": hit["file_name"],
        "file_size": int(hit["file_size"]),
        "md5sum": hit.get("md5sum"),
        "n_cases": len(cases),
        "patient_id": clean_str(case.get("submitter_id")),
        "project": clean_str((case.get("project") or {}).get("project_id")),
        "primary_site": clean_str(case.get("primary_site")),
        "disease_type": clean_str(case.get("disease_type")),
        "tss_code_gdc": clean_str(tss.get("code")),
        "tss_name_gdc": clean_str(tss.get("name")),
        "histology": first_valid(d.get("primary_diagnosis") for d in diagnoses),
        "organ_of_origin": first_valid(d.get("tissue_or_organ_of_origin") for d in diagnoses),
        "age_at_diagnosis_days": first_valid(d.get("age_at_diagnosis") for d in diagnoses),
        "race": clean_str((case.get("demographic") or {}).get("race")),
    }


# --------------------------------------------------------------------------- TSS コード表


class _TableParser(HTMLParser):
    """HTML 中のすべての表を行×セルの文字列リストとして集める．"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self._stack: list[list[list[str]]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._stack.append([])
        elif tag == "tr" and self._stack:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(re.sub(r"\s+", " ", "".join(self._cell)).strip())
            self._cell = None
        elif tag == "tr" and self._row is not None and self._stack:
            self._stack[-1].append(self._row)
            self._row = None
        elif tag == "table" and self._stack:
            self.tables.append(self._stack.pop())

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def parse_tss_table(html: str) -> dict[str, dict[str, str]]:
    """GDC の TSS コード表 HTML から ``{コード: {source_site, study_name, bcr}}`` を作る．"""
    parser = _TableParser()
    parser.feed(html)
    for rows in parser.tables:
        if not rows:
            continue
        header = [c.lower() for c in rows[0]]
        if header[:2] == ["tss code", "source site"]:
            out: dict[str, dict[str, str]] = {}
            for row in rows[1:]:
                if len(row) < 2 or not row[0]:
                    continue
                out[row[0]] = {
                    "source_site": row[1],
                    "study_name": row[2] if len(row) > 2 else "",
                    "bcr": row[3] if len(row) > 3 else "",
                }
            return out
    raise ValueError("TSS code table not found in the HTML")


def fetch_tss_table(cache_path: Path | None = None, *, url: str = TSS_TABLE_URL, refresh: bool = False) -> dict:
    """TSS コード表を取る．``cache_path`` に JSON があればそれを使う．"""
    if cache_path is not None and cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    table = parse_tss_table(net.get_text(url, timeout=120))
    if len(table) < 100:
        raise RuntimeError(f"TSS code table looks too small ({len(table)} rows)")
    if cache_path is not None:
        atomic_write_json(cache_path, table)
    return table


# --------------------------------------------------------------------------- SVS ヘッダ


class TiffError(ValueError):
    """TIFF として読めない，または必要なタグがない．"""


# TIFF のデータ型 → (struct の書式, バイト数)
_TYPE_FMT = {1: ("B", 1), 3: ("H", 2), 4: ("I", 4), 16: ("Q", 8)}
TAG_WIDTH, TAG_HEIGHT, TAG_COMPRESSION, TAG_DESCRIPTION = 256, 257, 259, 270
_MAX_IFD_ENTRIES = 4096


class _Window:
    """Range 要求の回数を減らす読み込み窓．

    最初に先頭 ``initial`` バイトを 1 回で取る（IFD が先頭付近にあるファイルはこれで足りる）．IFD がファイル末尾側に
    ある SVS では，窓の外が要るたびに，そこから ``readahead`` バイトを先読みして窓に加える．IFD の直後にタグの値
    （ImageDescription など）が続くので，通常は先頭と IFD の周りの 2 回で済む．
    """

    def __init__(self, fetch: Callable[[int, int], bytes], initial: int, readahead: int = 8192) -> None:
        self._fetch = fetch
        self._initial = initial
        self._readahead = readahead
        self._windows: list[tuple[int, bytes]] = []
        self.requests = 0

    def read(self, offset: int, length: int) -> bytes:
        for start, buf in self._windows:
            if start <= offset and offset + length <= start + len(buf):
                return buf[offset - start : offset - start + length]
        want = max(length, self._readahead if self._windows else self._initial)
        buf = self._fetch(offset, want)
        self.requests += 1
        self._windows.append((offset, buf))
        return buf[:length]


def _scalar(tag_entry: tuple[int, int, bytes], bo: str, name: str) -> int:
    typ, count, val = tag_entry
    if typ not in _TYPE_FMT or count < 1:
        raise TiffError(f"unsupported type {typ} for {name}")
    fmt, size = _TYPE_FMT[typ]
    return struct.unpack(bo + fmt, val[:size])[0]


def parse_tiff_ifd0(
    fetch: Callable[[int, int], bytes], *, initial_read: int = 16384, max_description: int = 65536
) -> dict[str, Any]:
    """TIFF（古典・BigTIFF，どちらのバイト順も）の最初の IFD を読む．

    ``fetch(offset, length)`` は指定範囲のバイト列を返す（ファイル末尾では短くてよい）．
    戻り値は ``width``, ``height``, ``compression``, ``description``（なければ空文字列），``tiff``（"classic" / "bigtiff"）．
    """
    win = _Window(fetch, initial_read)
    head = win.read(0, 16)
    if len(head) < 8:
        raise TiffError("file too short for a TIFF header")
    if head[:2] == b"II":
        bo = "<"
    elif head[:2] == b"MM":
        bo = ">"
    else:
        raise TiffError("not a TIFF (bad byte order mark)")
    magic = struct.unpack(bo + "H", head[2:4])[0]
    if magic == 42:
        big = False
        ifd_offset = struct.unpack(bo + "I", head[4:8])[0]
        count_size, entry_size, offset_size = 2, 12, 4
    elif magic == 43:
        if len(head) < 16:
            raise TiffError("short BigTIFF header")
        if struct.unpack(bo + "H", head[4:6])[0] != 8:
            raise TiffError("unsupported BigTIFF offset size")
        big = True
        ifd_offset = struct.unpack(bo + "Q", head[8:16])[0]
        count_size, entry_size, offset_size = 8, 20, 8
    else:
        raise TiffError(f"unsupported TIFF magic {magic}")

    raw_count = win.read(ifd_offset, count_size)
    if len(raw_count) < count_size:
        raise TiffError("IFD offset beyond the end of the file")
    n_entries = struct.unpack(bo + ("Q" if big else "H"), raw_count)[0]
    if not 0 < n_entries <= _MAX_IFD_ENTRIES:
        raise TiffError(f"implausible IFD entry count {n_entries}")
    raw = win.read(ifd_offset + count_size, n_entries * entry_size)
    if len(raw) < n_entries * entry_size:
        raise TiffError("truncated IFD")

    tags: dict[int, tuple[int, int, bytes]] = {}
    for i in range(n_entries):
        e = raw[i * entry_size : (i + 1) * entry_size]
        if big:
            tag, typ, count = struct.unpack(bo + "HHQ", e[:12])
            val = e[12:20]
        else:
            tag, typ, count = struct.unpack(bo + "HHI", e[:8])
            val = e[8:12]
        tags.setdefault(tag, (typ, count, val))

    for needed, name in ((TAG_WIDTH, "ImageWidth"), (TAG_HEIGHT, "ImageLength")):
        if needed not in tags:
            raise TiffError(f"{name} tag missing in the first IFD")
    out: dict[str, Any] = {
        "tiff": "bigtiff" if big else "classic",
        "width": _scalar(tags[TAG_WIDTH], bo, "ImageWidth"),
        "height": _scalar(tags[TAG_HEIGHT], bo, "ImageLength"),
        "compression": _scalar(tags[TAG_COMPRESSION], bo, "Compression") if TAG_COMPRESSION in tags else None,
        "description": "",
    }
    if TAG_DESCRIPTION in tags:
        typ, count, val = tags[TAG_DESCRIPTION]
        if typ == 2 and count > 0:
            if count <= offset_size:
                raw_desc = val[:count]
            else:
                offset = struct.unpack(bo + ("Q" if big else "I"), val[:offset_size])[0]
                raw_desc = win.read(offset, min(count, max_description))
            out["description"] = raw_desc.split(b"\x00", 1)[0].decode("latin-1")
    out["requests"] = win.requests
    return out


def _to_float(text: str) -> float | None:
    try:
        v = float(text.strip())
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def parse_aperio_description(description: str) -> dict[str, Any]:
    """Aperio の ImageDescription（``|`` 区切りの ``キー = 値``）から必要な項目だけ取り出す．

    取り出すのは ``app_mag``，``mpp``，``scanscope_id``，``scan_date``．``User`` や ``Filename`` など
    他の項目は読まない．``mpp`` は正の有限値のときだけ入れる（0 以下は欠損扱い）．
    """
    out: dict[str, Any] = {"is_aperio": description.lstrip().startswith("Aperio"), "app_mag": None, "mpp": None, "scanscope_id": None, "scan_date": None}
    seen: set[str] = set()
    for segment in description.split("|")[1:]:
        key, sep, value = segment.partition("=")
        if not sep:
            continue
        key = key.strip().lower()
        value = value.strip()
        if key in seen:
            continue
        if key == "appmag":
            out["app_mag"] = _to_float(value)
        elif key == "mpp":
            mpp = _to_float(value)
            out["mpp"] = mpp if mpp is not None and mpp > 0 else None
        elif key == "scanscope id":
            out["scanscope_id"] = value or None
        elif key == "date":
            out["scan_date"] = value or None
        else:
            continue
        seen.add(key)
    return out


def parse_svs_header(fetch: Callable[[int, int], bytes], *, initial_read: int = 16384, max_description: int = 65536) -> dict[str, Any]:
    """SVS のレベル 0 の幅・高さ・圧縮方式と Aperio のメタデータ（MPP など）を読む．"""
    ifd = parse_tiff_ifd0(fetch, initial_read=initial_read, max_description=max_description)
    meta = parse_aperio_description(ifd["description"])
    return {
        "tiff": ifd["tiff"],
        "width": ifd["width"],
        "height": ifd["height"],
        "compression": ifd["compression"],
        "app_mag": meta["app_mag"],
        "mpp": meta["mpp"],
        "scanscope_id": meta["scanscope_id"],
        "scan_date": meta["scan_date"],
        "is_aperio": meta["is_aperio"],
        "requests": ifd["requests"],
    }


def gdc_fetcher(file_id: str, *, api: str = GDC_API, tries: int = 6, timeout: float = 60.0) -> Callable[[int, int], bytes]:
    """GDC の data エンドポイントに対する ``fetch(offset, length)``．"""
    url = f"{api}/data/{file_id}"

    def fetch(offset: int, length: int) -> bytes:
        body, _ = net.range_get(url, offset, length, tries=tries, timeout=timeout)
        return body

    return fetch


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def probe_one(
    file_id: str,
    *,
    fetcher: Callable[[str], Callable[[int, int], bytes]] = gdc_fetcher,
    initial_read: int = 16384,
    max_description: int = 65536,
) -> dict[str, Any]:
    """1 枚の SVS ヘッダを読み，キャッシュ用の 1 レコードにする（失敗は ``ok: False`` と ``error``）．"""
    try:
        info = parse_svs_header(fetcher(file_id), initial_read=initial_read, max_description=max_description)
        info.pop("is_aperio", None)
        info.pop("requests", None)
        return {"file_id": file_id, "ok": True, **info, "probed_at": _now()}
    except Exception as e:  # noqa: BLE001  ネットワーク・形式の別なく記録して先へ進む
        return {"file_id": file_id, "ok": False, "error": f"{type(e).__name__}: {e}"[:300], "probed_at": _now()}


def probe_headers(
    file_ids: list[str],
    cache_path: Path,
    *,
    workers: int = 64,
    passes: int = 2,
    initial_read: int = 16384,
    max_description: int = 65536,
    fetcher: Callable[[str], Callable[[int, int], bytes]] = gdc_fetcher,
    progress_every: int = 500,
) -> dict[str, dict]:
    """``file_ids`` の SVS ヘッダを並列に読み，``cache_path``（JSON Lines）に追記する．

    すでに成功している ID は読み直さない．失敗したものは ``passes`` 回まで続けて再試行する．
    戻り値は ID ごとの最新レコード（失敗のまま残ったものは ``ok: False``）．
    """
    cache = JsonlCache(cache_path, key="file_id")
    records = cache.load()
    wanted = list(dict.fromkeys(file_ids))
    try:
        for p in range(1, passes + 1):
            todo = [f for f in wanted if not records.get(f, {}).get("ok")]
            if not todo:
                break
            t0 = time.time()
            _log.info("SVS ヘッダ取得 pass %d/%d: %d 枚（接続 %d，既取得 %d 枚）", p, passes, len(todo), workers, len(wanted) - len(todo))
            done = errors = 0
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {
                    ex.submit(probe_one, f, fetcher=fetcher, initial_read=initial_read, max_description=max_description): f
                    for f in todo
                }
                for fut in as_completed(futs):
                    rec = fut.result()
                    cache.append(rec)
                    records[rec["file_id"]] = rec
                    done += 1
                    errors += 0 if rec["ok"] else 1
                    if done % progress_every == 0 or done == len(todo):
                        el = time.time() - t0
                        rate = done / max(el, 1e-9)
                        _log.info("  %d/%d（失敗 %d）経過 %s，残り約 %s", done, len(todo), errors, human_duration(el), human_duration((len(todo) - done) / max(rate, 1e-9)))
    finally:
        cache.close()
    return {f: records[f] for f in wanted if f in records}
