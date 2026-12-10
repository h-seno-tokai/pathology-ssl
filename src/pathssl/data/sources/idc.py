"""NCI Imaging Data Commons（IDC）の索引から，TCGA スライドの DICOM シリーズと取得 URL を引く．

IDC は TCGA のスライドを DICOM（WSI）として公開している．レベル 0 のタイルは通常 GDC の SVS とビット列まで
同一で（レベル 0 の大きさが SVS ヘッダと違うものは ``dims_mismatch`` で除外する），GCS から匿名で取れる．
索引は ``idc-index-data`` の版（``IDC_VERSION``．IDC のデータのリリースは v24）に固定する．

- ``idc_index.parquet``: PyPI の ``idc-index-data`` 同梱のもの（版が一致しなければ止める）
- ``sm_index.parquet`` / ``sm_instance_index.parquet``: 同じ版の GitHub リリースの資産（SHA-256 を照合して保存）

スライドとシリーズの対応は ``ContainerIdentifier``（スライドのバーコード）で取る．
"""

from __future__ import annotations

import base64
import binascii
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from pathssl.data.core import net
from pathssl.data.core.files import atomic_write_text
from pathssl.data.core.log import get_logger

IDC_VERSION = "24.2.2"
RELEASE_URL = "https://github.com/ImagingDataCommons/idc-index-data/releases/download"
BUCKET_URL = "https://storage.googleapis.com/idc-open-data"

_IDC_INDEX_COLUMNS = ["collection_id", "PatientID", "SeriesInstanceUID", "Modality", "crdc_series_uuid", "series_size_MB", "instanceCount"]
_SM_INDEX_COLUMNS = [
    "SeriesInstanceUID",
    "ContainerIdentifier",
    "min_PixelSpacing_2sf",
    "max_TotalPixelMatrixColumns",
    "max_TotalPixelMatrixRows",
    "ObjectiveLensPower",
]
_SM_INSTANCE_COLUMNS = [
    "SOPInstanceUID",
    "SeriesInstanceUID",
    "PixelSpacing_0",
    "ImageType",
    "TransferSyntaxUID",
    "instance_size",
    "TotalPixelMatrixColumns",
    "TotalPixelMatrixRows",
    "crdc_instance_uuid",
]

_log = get_logger("idc")


# --------------------------------------------------------------------------- 索引の取得


def release_asset_url(name: str, version: str = IDC_VERSION, base: str = RELEASE_URL) -> str:
    return f"{base}/{version}/{name}"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for buf in iter(lambda: fh.read(8 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def ensure_release_parquet(
    name: str,
    cache_dir: str | Path,
    *,
    version: str = IDC_VERSION,
    base: str = RELEASE_URL,
    get_text: Callable[..., str] = net.get_text,
    download: Callable[..., None] = net.download_to_file,
) -> Path:
    """リリースの ``<name>.parquet`` を ``cache_dir`` に用意して返す．

    保存済みで SHA-256（リリースの ``.sha256``）が合えば通信しない．合わなければ取り直す．
    """
    cache_dir = Path(cache_dir)
    dest = cache_dir / f"{name}.parquet"
    sidecar = cache_dir / f"{name}.parquet.sha256"
    if dest.exists() and sidecar.exists():
        want = sidecar.read_text().split()[0].lower()
        if _file_sha256(dest) == want:
            return dest
        _log.warning("%s の SHA-256 が一致しないので取り直す", dest.name)
    text = get_text(release_asset_url(f"{name}.parquet.sha256", version, base), timeout=60)
    want = text.split()[0].lower()
    if len(want) != 64:
        raise RuntimeError(f"unexpected checksum file for {name}: {text[:80]!r}")
    _log.info("IDC %s: %s.parquet を取得", version, name)
    download(release_asset_url(f"{name}.parquet", version, base), dest, sha256=want)
    atomic_write_text(sidecar, f"{want}  {name}.parquet\n")
    return dest


def idc_index_path(cache_dir: str | Path, *, version: str = IDC_VERSION) -> Path:
    """``idc_index.parquet`` の場所．``idc-index-data`` が入っていればその同梱ファイル，なければリリースから取る．"""
    try:
        import idc_index_data  # type: ignore[import-not-found]
    except ImportError:
        _log.warning("idc-index-data が入っていないので idc_index.parquet をリリースから取る")
        return ensure_release_parquet("idc_index", cache_dir, version=version)
    if idc_index_data.__version__ != version:
        raise RuntimeError(
            f"idc-index-data {idc_index_data.__version__} が入っているが，固定する版は {version}"
            f"（pip install idc-index-data=={version}）"
        )
    return Path(idc_index_data.IDC_INDEX_PARQUET_FILEPATH)


def load_tcga_series(cache_dir: str | Path, *, version: str = IDC_VERSION) -> pd.DataFrame:
    """TCGA のスライド顕微鏡（SM）シリーズの表．列は

    ``series_uid``，``series_uuid``（crdc_series_uuid），``collection_id``，``patient_id``，``barcode``（スライドのバーコード），
    ``size_mb``，``n_instances``，``width``，``height``（レベル 0），``pixel_spacing_um``（2 桁，参考）．
    """
    idc = pd.read_parquet(idc_index_path(cache_dir, version=version), columns=_IDC_INDEX_COLUMNS, filters=[("Modality", "==", "SM")])
    idc = idc[idc["collection_id"].str.startswith("tcga_")]
    sm = pd.read_parquet(ensure_release_parquet("sm_index", cache_dir, version=version), columns=_SM_INDEX_COLUMNS)
    merged = idc.merge(sm, on="SeriesInstanceUID", how="inner")
    out = pd.DataFrame(
        {
            "series_uid": merged["SeriesInstanceUID"],
            "series_uuid": merged["crdc_series_uuid"],
            "collection_id": merged["collection_id"],
            "patient_id": merged["PatientID"],
            "barcode": merged["ContainerIdentifier"].astype(str).str.strip(),
            "size_mb": merged["series_size_MB"].astype("float64"),
            "n_instances": merged["instanceCount"].astype("Int64"),
            "width": merged["max_TotalPixelMatrixColumns"].astype("Int64"),
            "height": merged["max_TotalPixelMatrixRows"].astype("Int64"),
            "pixel_spacing_um": merged["min_PixelSpacing_2sf"].astype("float64") * 1000.0,
        }
    )
    return out.reset_index(drop=True)


def image_kind(image_type) -> str:
    """DICOM の ImageType（例 ``DERIVED/PRIMARY/VOLUME/NONE``）の 3 番目から種別を決める．

    ``volume``（ピラミッドの各レベル），``thumbnail``，``label``，``overview``，それ以外は ``other``．
    """
    try:
        parts = [str(p).upper() for p in image_type]
    except TypeError:
        return "other"
    if len(parts) > 2 and parts[2] in ("VOLUME", "THUMBNAIL", "LABEL", "OVERVIEW"):
        return parts[2].lower()
    return "other"


def load_instances(series_uids, cache_dir: str | Path, *, version: str = IDC_VERSION) -> pd.DataFrame:
    """指定シリーズのインスタンス（DICOM ファイル）の表．列は

    ``series_uid``，``sop_instance_uid``，``instance_uuid``（crdc_instance_uuid），``instance_size``，``kind``，
    ``width``，``height``，``pixel_spacing_um``，``transfer_syntax``．
    """
    wanted = set(series_uids)
    inst = pd.read_parquet(ensure_release_parquet("sm_instance_index", cache_dir, version=version), columns=_SM_INSTANCE_COLUMNS)
    inst = inst[inst["SeriesInstanceUID"].isin(wanted)]
    out = pd.DataFrame(
        {
            "series_uid": inst["SeriesInstanceUID"].to_numpy(),
            "sop_instance_uid": inst["SOPInstanceUID"].to_numpy(),
            "instance_uuid": inst["crdc_instance_uuid"].to_numpy(),
            "instance_size": inst["instance_size"].astype("Int64").to_numpy(),
            "kind": [image_kind(t) for t in inst["ImageType"]],
            "width": inst["TotalPixelMatrixColumns"].astype("Int64").to_numpy(),
            "height": inst["TotalPixelMatrixRows"].astype("Int64").to_numpy(),
            "pixel_spacing_um": inst["PixelSpacing_0"].astype("float64").to_numpy() * 1000.0,
            "transfer_syntax": inst["TransferSyntaxUID"].to_numpy(),
        }
    )
    return out.sort_values(["series_uid", "width", "sop_instance_uid"], ascending=[True, False, True]).reset_index(drop=True)


def series_aggregates(instances: pd.DataFrame) -> pd.DataFrame:
    """シリーズごとの集計．取得するのは ``volume`` のインスタンスだけ（サムネイル等は取らない）．

    列は ``series_uid``，``n_instances``，``n_volume``，``volume_bytes``，``l0_width``，``l0_height``，``l0_pixel_spacing_um``．
    レベル 0 は ``volume`` のうち幅が最大のもの．
    """
    rows = []
    for uid, g in instances.groupby("series_uid", sort=False):
        vol = g[g["kind"] == "volume"]
        l0 = vol.loc[vol["width"].idxmax()] if len(vol) else None
        rows.append(
            {
                "series_uid": uid,
                "n_instances": len(g),
                "n_volume": len(vol),
                "volume_bytes": int(vol["instance_size"].sum()) if len(vol) else 0,
                "l0_width": l0["width"] if l0 is not None else pd.NA,
                "l0_height": l0["height"] if l0 is not None else pd.NA,
                "l0_pixel_spacing_um": float(l0["pixel_spacing_um"]) if l0 is not None else float("nan"),
            }
        )
    out = pd.DataFrame(rows, columns=["series_uid", "n_instances", "n_volume", "volume_bytes", "l0_width", "l0_height", "l0_pixel_spacing_um"])
    return out.astype({"n_instances": "Int64", "n_volume": "Int64", "volume_bytes": "Int64", "l0_width": "Int64", "l0_height": "Int64"})


# --------------------------------------------------------------------------- スライドとシリーズの対応


@dataclass(frozen=True)
class SeriesChoice:
    """1 枚のスライドに対するシリーズの選択結果．

    ``status``: ``absent``（IDC にない）／``unique``（候補 1 つ）／``by_size``（複数のうちレベル 0 の大きさが SVS と
    一致するものが 1 つ）／``ambiguous``（決められない）．``dims_match`` はレベル 0 の大きさが SVS ヘッダと一致するか
    （どちらかが不明なら None）．
    """

    status: str
    series: dict[str, Any] | None
    n_candidates: int
    dims_match: bool | None


def _dims_equal(row: dict[str, Any], width: int | None, height: int | None) -> bool | None:
    if width is None or height is None or pd.isna(row.get("width")) or pd.isna(row.get("height")):
        return None
    return int(row["width"]) == int(width) and int(row["height"]) == int(height)


def choose_series(candidates: list[dict[str, Any]], width: int | None, height: int | None) -> SeriesChoice:
    """同じバーコードのシリーズ候補から 1 つ選ぶ．

    候補が 1 つならそれ．複数なら，レベル 0 の大きさが SVS ヘッダ（``width`` × ``height``）と
    一致するものがちょうど 1 つのときだけ選び，それ以外は ``ambiguous``．
    """
    n = len(candidates)
    if n == 0:
        return SeriesChoice("absent", None, 0, None)
    if n == 1:
        return SeriesChoice("unique", candidates[0], 1, _dims_equal(candidates[0], width, height))
    matching = [c for c in candidates if _dims_equal(c, width, height)]
    if len(matching) == 1:
        return SeriesChoice("by_size", matching[0], n, True)
    return SeriesChoice("ambiguous", None, n, None)


def group_series_by_barcode(series: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in series.to_dict("records"):
        groups.setdefault(rec["barcode"], []).append(rec)
    return groups


# --------------------------------------------------------------------------- 取得 URL・検証


def instance_url(series_uuid: str, instance_uuid: str, base: str = BUCKET_URL) -> str:
    """GCS の匿名取得 URL．"""
    return f"{base}/{series_uuid}/{instance_uuid}.dcm"


def parse_goog_hash(value: str | None) -> dict[str, bytes]:
    """``x-goog-hash`` ヘッダ（``crc32c=...,md5=...``，値は base64）を ``{"crc32c": bytes, "md5": bytes}`` にする．"""
    out: dict[str, bytes] = {}
    if not value:
        return out
    for part in value.split(","):
        key, sep, val = part.strip().partition("=")
        if sep and key in ("crc32c", "md5"):
            try:
                out[key] = base64.b64decode(val.strip(), validate=True)
            except (binascii.Error, ValueError):
                continue
    return out


def goog_md5_hex(value: str | None) -> str | None:
    """``x-goog-hash`` の md5 を 16 進にする（含まれなければ None）．"""
    md5 = parse_goog_hash(value).get("md5")
    return md5.hex() if md5 is not None else None


def verify_download(path: str | Path, *, size: int | None, md5_hex: str | None, expected_md5_hex: str | None) -> tuple[bool, str]:
    """保存したファイルを大きさと md5 で検査する．戻り値は (合格, 理由)．

    ``md5_hex`` は保存したファイルの md5，``expected_md5_hex`` は GCS の ``x-goog-hash`` から得た値
    （GCS が md5 を返さないときは None で，大きさだけを見る）．
    """
    actual = Path(path).stat().st_size
    if size is not None and actual != size:
        return False, f"size {actual} != {size}"
    if expected_md5_hex is not None and (md5_hex or "").lower() != expected_md5_hex.lower():
        return False, f"md5 {md5_hex} != {expected_md5_hex}"
    return True, "ok"
