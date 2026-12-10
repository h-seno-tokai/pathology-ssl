#!/usr/bin/env python
"""TCGA の事前学習のデータ（シャードと Parquet）から，試験用の小さな部分集合を作る．

入力は ``pathssl-data run`` の出力の根（``slides.parquet``，``tiles/pretrain/<magcode>/b*.parquet``，
``shards/pretrain/<magcode>/*.tar``，``analysis/institution_map_v1.csv``）．出力は同じ配置の小さな写し:

    slides.parquet                                  選んだスライドの行（列は元と同じ．マスクから求めた列は null）
    analysis/institution_map_v1.csv                 選んだスライドの施設の行
    tiles/pretrain/<magcode>/b000.parquet           タイルの表（列は元と同じ．マスクから求めた列は null．行の順がシャードの中の順）
    shards/pretrain/<magcode>/pretrain-<magcode>-b000-0000.tar
    manifest.json                                   枚数，内訳，各ファイルの大きさと md5

選び方（すべて ``--salt`` から決まり，実行のたびに同じ結果になる）:

1. スライド: ``split`` が ``pretrain``，``run_status`` が ``tiled`` で，4 つの倍率すべてにタイルがあり，バーコードが TCGA の
   診断スライドの形のもの．``sha256(salt|slide_id)`` の順に，プロジェクトごとに患者が重ならないように ``--slides-per-project`` 枚．
2. タイル: スライドと倍率ごとに，JPEG が ``--max-tile-bytes`` 以下のタイルを ``sha256(salt|key)`` の順に ``--tiles-per-slide`` 枚．
   足りないスライドは飛ばして次のスライドを使う．
3. シャードの中の順: ``sha256(salt|magcode|key)`` の順．

確かめること: タイルごとに，キーの先頭がスライドの ID，タイルの表とスライドの表のバーコード・患者・プロジェクトが一致し，
バーコードが TCGA の形，プロジェクトが ``TCGA-`` で始まること．元のシャードの tar のヘッダの名前と大きさ，JPEG が 392 px の RGB であること．
``--gdc-check`` を付けると，GDC の API（``/files/<slide_id>``）でファイル名・md5・プロジェクト・公開の区分も照合する．
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from pathssl.data.shards import tario  # TarWriter，member_name，member_size，crc32，verify_shard

MAGCODES = ("m025", "m050", "m100", "m200")
SPLIT = "pretrain"
TILE_SIZE = 392
BATCH = 0
BARCODE = re.compile(r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-\d{2}[A-Z]-\d{2}-DX[0-9A-Z]+$")
UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
GDC_FILES = "https://api.gdc.cancer.gov/files/"
# 組織・アーチファクトのマスク（GrandQC）から求めた列．学習と試験は使わないので，値を null にして書く
MASK_TILE_COLUMNS = ("tissue_frac", "artifact_frac", "background_frac")
MASK_SLIDE_PREFIXES = ("mask_", "align_")
DEFAULT_PROJECTS = ("TCGA-BRCA", "TCGA-COAD", "TCGA-KIRC", "TCGA-LUAD")


def _rank(salt: str, *parts: object) -> str:
    return hashlib.sha256("|".join([salt, *map(str, parts)]).encode()).hexdigest()


def null_mask_columns(table: pa.Table) -> pa.Table:
    """マスクから求めた列（``MASK_TILE_COLUMNS``，``mask_*``，``align_*``）の値を null にした表（型はそのまま）．"""
    for i, f in enumerate(table.schema):
        if f.name in MASK_TILE_COLUMNS or f.name.startswith(MASK_SLIDE_PREFIXES):
            table = table.set_column(i, f, pa.nulls(len(table), type=f.type))
    return table


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def read_excluded(path: Path | None) -> set[str]:
    """除くスライドの一覧（CSV．列 ``slide_id``，または ``slide_ids``（セミコロン区切り））．"""
    if path is None:
        return set()
    df = pd.read_csv(path)
    if "slide_id" in df:
        return set(df["slide_id"].astype(str))
    return {s for v in df["slide_ids"].astype(str) for s in v.split(";") if s}


def candidate_slides(slides: pd.DataFrame, projects: list[str], excluded: set[str], salt: str) -> pd.DataFrame:
    ok = (slides["split"] == SPLIT) & (slides["run_status"] == "tiled") & slides["project"].isin(projects)
    for m in MAGCODES:
        ok &= slides[f"n_written_{m}"].fillna(0) > 0
    ok &= slides["slide_barcode"].astype(str).map(lambda b: bool(BARCODE.match(b)))
    ok &= ~slides["slide_id"].isin(excluded)
    c = slides[ok].copy()
    c["_rank"] = [_rank(salt, s) for s in c["slide_id"]]
    return c.sort_values("_rank")


def shard_offsets(table: pd.DataFrame) -> np.ndarray:
    """タイルの表（1 つの b*.parquet．行の順がシャードの中の順）の各行の，本体の先頭のオフセット．"""
    size = table["jpeg_bytes"].to_numpy(np.int64)
    member = np.array([tario.member_size(int(n)) for n in size], dtype=np.int64)
    off = np.empty_like(size)
    for _, idx in table.groupby("shard", sort=False).indices.items():
        idx = np.sort(idx)
        if len(idx) and (np.diff(idx) != 1).any():
            raise RuntimeError("シャードの行が連続していない")
        c = np.cumsum(member[idx])
        off[idx] = c - member[idx] + tario.BLOCK
    return off


def read_member(path: Path, offset: int, size: int, key: str) -> bytes:
    """元のシャードからメンバーの本体を読み，tar のヘッダの名前と大きさを確かめる．"""
    with open(path, "rb") as f:
        f.seek(offset - tario.BLOCK)
        head = f.read(tario.BLOCK)
        data = f.read(size)
    name = head[:100].rstrip(b"\0").decode()
    hsize = int(head[124:136].rstrip(b"\0 ").decode() or "0", 8)
    if name != f"{key}.jpg" or hsize != size or len(data) != size:
        raise RuntimeError(f"{path.name}: ヘッダが合わない（{name}，{hsize} != {key}.jpg，{size}）")
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        if im.mode != "RGB" or im.size != (TILE_SIZE, TILE_SIZE):
            raise RuntimeError(f"{key}: {TILE_SIZE} px の RGB でない（{im.mode} {im.size}）")
    return data


def check_tcga(tiles: pd.DataFrame, slides: pd.DataFrame) -> dict:
    """タイルごとに TCGA のスライドであることを確かめる．"""
    s = slides.set_index("slide_id")
    n = 0
    for r in tiles.itertuples(index=False):
        if r.slide_id not in s.index:
            raise RuntimeError(f"{r.key}: スライドの表にない")
        row = s.loc[r.slide_id]
        bc = str(row["slide_barcode"])
        checks = {
            "key": r.key.split("_")[0] == r.slide_id and bool(UUID.match(r.slide_id)),
            "barcode": bool(BARCODE.match(bc)) and r.slide_barcode == bc,
            "patient": r.patient_id == row["patient_id"] == bc[:12],
            "project": r.project == row["project"] and str(r.project).startswith("TCGA-"),
            "file_name": str(row["file_name"]).startswith(bc + ".") and str(row["file_name"]).endswith(".svs"),
            "split": r.split == row["split"] == SPLIT,
        }
        bad = [k for k, v in checks.items() if not v]
        if bad:
            raise RuntimeError(f"{r.key}: TCGA の照合に失敗（{bad}）")
        n += 1
    return {"tiles_checked": n, "slides_checked": int(tiles["slide_id"].nunique())}


def check_gdc(slides: pd.DataFrame, timeout: float = 30.0) -> list[dict]:
    """GDC の API で，スライドの ID がその名前・md5・プロジェクトの公開の診断スライドであることを確かめる．"""
    fields = "file_name,md5sum,access,data_type,experimental_strategy,cases.project.project_id,cases.submitter_id"
    out = []
    for r in slides.itertuples(index=False):
        with urllib.request.urlopen(f"{GDC_FILES}{r.slide_id}?fields={fields}", timeout=timeout) as resp:
            d = json.load(resp)["data"]
        case = d["cases"][0]
        res = {
            "slide_id": r.slide_id,
            "file_name": d["file_name"] == r.file_name,
            "md5sum": d["md5sum"] == r.md5sum,
            "project": case["project"]["project_id"] == r.project,
            "patient": case["submitter_id"] == r.patient_id,
            "access_open": d["access"] == "open",
            "diagnostic_slide": d["data_type"] == "Slide Image" and d["experimental_strategy"] == "Diagnostic Slide",
        }
        if not all(v for k, v in res.items() if k != "slide_id"):
            raise RuntimeError(f"GDC の照合に失敗: {res}")
        out.append(res)
    return out


def select(root: Path, slides: pd.DataFrame, cand: pd.DataFrame, projects: list[str], per_project: int,
           per_slide: int, max_tile_bytes: int, salt: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """スライドとタイルを選ぶ．戻り値は（スライドの行，タイルの行（列 ``src_path``，``src_offset`` 付き））."""
    cache: dict[tuple[str, int], pd.DataFrame] = {}

    def tile_table(m: str, batch: int) -> pd.DataFrame:
        if (m, batch) not in cache:
            t = pd.read_parquet(root / "tiles" / SPLIT / m / f"b{batch:03d}.parquet")
            t["src_offset"] = shard_offsets(t)
            cache[(m, batch)] = t
        return cache[(m, batch)]

    chosen, parts = [], []
    for p in projects:
        got, patients = 0, set()
        for r in cand[cand["project"] == p].itertuples(index=False):
            if got == per_project:
                break
            if r.patient_id in patients:
                continue
            picks = []
            for m in MAGCODES:
                t = tile_table(m, int(r.batch))
                t = t[(t["slide_id"] == r.slide_id) & (t["jpeg_bytes"] <= max_tile_bytes)].copy()
                if len(t) < per_slide:
                    break
                t["_rank"] = [_rank(salt, k) for k in t["key"]]
                picks.append(t.sort_values("_rank").head(per_slide))
            if len(picks) < len(MAGCODES):
                continue
            chosen.append(r.slide_id)
            patients.add(r.patient_id)
            parts.extend(picks)
            got += 1
        if got < per_project:
            raise RuntimeError(f"{p}: 条件に合うスライドが {got} 枚しかない")
    tiles = pd.concat(parts, ignore_index=True)
    tiles["src_path"] = [str(root / "shards" / SPLIT / m / s) for m, s in zip(tiles["magcode"], tiles["shard"])]
    return slides[slides["slide_id"].isin(chosen)].copy(), tiles


def write_fixture(out: Path, root: Path, slides_sel: pd.DataFrame, tiles: pd.DataFrame, salt: str) -> pd.DataFrame:
    slides_schema = pq.read_schema(root / "slides.parquet")
    tile_schema = pq.read_schema(next((root / "tiles" / SPLIT / MAGCODES[0]).glob("b*.parquet")))
    tile_cols = [f.name for f in tile_schema if f.name != "__index_level_0__"]

    for m in MAGCODES:
        t = tiles[tiles["magcode"] == m].copy()
        t["_order"] = [_rank(salt, m, k) for k in t["key"]]
        t = t.sort_values("_order").reset_index(drop=True)
        name = f"{SPLIT}-{m}-b{BATCH:03d}-0000.tar"
        sdir = out / "shards" / SPLIT / m
        tdir = out / "tiles" / SPLIT / m
        sdir.mkdir(parents=True, exist_ok=True)
        tdir.mkdir(parents=True, exist_ok=True)
        keys, sizes, crcs = [], [], []
        with tario.TarWriter(sdir / name) as w:
            for r in t.itertuples(index=False):
                data = read_member(Path(r.src_path), int(r.src_offset), int(r.jpeg_bytes), r.key)
                w.add(tario.member_name(r.key), data)
                keys.append(r.key)
                sizes.append(len(data))
                crcs.append(tario.crc32(data))
        tario.verify_shard(sdir / name, keys, sizes, crcs, tile_size=TILE_SIZE, decode_samples=len(keys))
        t["shard"] = name
        pq.write_table(null_mask_columns(pa.Table.from_pandas(
            t[tile_cols], schema=pa.schema([tile_schema.field(c) for c in tile_cols]), preserve_index=False)),
            tdir / f"b{BATCH:03d}.parquet")

    s = slides_sel.copy()
    for m in MAGCODES:
        n = tiles[tiles["magcode"] == m].groupby("slide_id").size()
        s[f"n_planned_{m}"] = s["slide_id"].map(n).fillna(0).astype(s[f"n_planned_{m}"].dtype)
        s[f"n_written_{m}"] = s["slide_id"].map(n).fillna(0).astype(s[f"n_written_{m}"].dtype)
    s["batch"] = pd.array([BATCH] * len(s), dtype=s["batch"].dtype)
    s = s.sort_values("slide_barcode").reset_index(drop=True)
    cols = [f.name for f in slides_schema if f.name != "__index_level_0__"]
    pq.write_table(null_mask_columns(pa.Table.from_pandas(
        s[cols], schema=pa.schema([slides_schema.field(c) for c in cols]), preserve_index=False)), out / "slides.parquet")

    imap = pd.read_csv(root / "analysis" / "institution_map_v1.csv")
    (out / "analysis").mkdir(exist_ok=True)
    imap[imap["institution_raw"].isin(set(s["institution"]))].to_csv(out / "analysis" / "institution_map_v1.csv",
                                                                       index=False)
    return s


def scan_strings(out: Path, forbidden: list[str]) -> None:
    """出力の文字列（Parquet の文字列の列，CSV）に，入力のパスなどの文字列が無いことを確かめる．"""
    for f in sorted(out.rglob("*")):
        if f.suffix == ".parquet":
            df = pd.read_parquet(f)
            text = "\n".join(df[c].astype(str).str.cat(sep="\n") for c in df.columns if df[c].dtype == object
                             or str(df[c].dtype).startswith(("string", "str")))
        elif f.suffix == ".csv":
            text = f.read_text(encoding="utf-8")
        else:
            continue
        hit = [w for w in forbidden if w and w in text]
        if hit:
            raise RuntimeError(f"{f}: 入力のパスを含む（{hit}）")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", required=True, type=Path, help="データの根（slides.parquet，tiles/，shards/ のある所）")
    ap.add_argument("--out", required=True, type=Path, help="出力先")
    ap.add_argument("--projects", nargs="+", default=list(DEFAULT_PROJECTS))
    ap.add_argument("--slides-per-project", type=int, default=2)
    ap.add_argument("--tiles-per-slide", type=int, default=2, help="スライドと倍率ごとの枚数")
    ap.add_argument("--max-tile-bytes", type=int, default=65000, help="選ぶタイルの JPEG の大きさの上限")
    ap.add_argument("--max-total-bytes", type=int, default=5_000_000, help="出力の合計の上限（超えたら失敗）")
    ap.add_argument("--exclude-slides", type=Path, help="除くスライドの CSV（列 slide_id か slide_ids）")
    ap.add_argument("--salt", default="tcga-mini-v1")
    ap.add_argument("--gdc-check", action="store_true", help="GDC の API でスライドを照合する")
    a = ap.parse_args(argv)

    root, out = a.data_root.resolve(), a.out.resolve()
    if out == root or root in out.parents:
        raise SystemExit("出力先をデータの根の中にしない")
    for d in ("shards", "tiles", "analysis"):
        if (out / d).exists() and any((out / d).rglob("*")):
            raise SystemExit(f"出力先に {d}/ がある．消してから実行する: {out / d}")
    out.mkdir(parents=True, exist_ok=True)

    projects = [p if p.startswith("TCGA-") else f"TCGA-{p}" for p in a.projects]
    slides = pd.read_parquet(root / "slides.parquet")
    cand = candidate_slides(slides, projects, read_excluded(a.exclude_slides), a.salt)
    slides_sel, tiles = select(root, slides, cand, projects, a.slides_per_project, a.tiles_per_slide,
                               a.max_tile_bytes, a.salt)
    tcga = check_tcga(tiles, slides_sel)
    gdc = check_gdc(slides_sel) if a.gdc_check else None
    s = write_fixture(out, root, slides_sel, tiles, a.salt)
    scan_strings(out, [str(root), str(a.data_root)])
    tcga_out = check_tcga(pd.concat([pd.read_parquet(f) for f in sorted((out / "tiles").rglob("*.parquet"))]),
                          pd.read_parquet(out / "slides.parquet"))

    names = ["slides.parquet", "analysis/institution_map_v1.csv"]
    for m in MAGCODES:
        names += [f"tiles/{SPLIT}/{m}/b{BATCH:03d}.parquet", f"shards/{SPLIT}/{m}/{SPLIT}-{m}-b{BATCH:03d}-0000.tar"]
    files = {n: {"bytes": (out / n).stat().st_size, "md5": _md5(out / n)} for n in names}
    total = sum(v["bytes"] for v in files.values())
    manifest = {
        "tiles": int(len(tiles)),
        "slides": int(len(s)),
        "tiles_by_magcode": {m: int((tiles["magcode"] == m).sum()) for m in MAGCODES},
        "slides_by_project": {k: int(v) for k, v in s["project"].value_counts().sort_index().items()},
        "tiles_by_project": {k: int(v) for k, v in tiles["project"].value_counts().sort_index().items()},
        "slide_barcodes": s["slide_barcode"].tolist(),
        "selection": {"projects": projects, "slides_per_project": a.slides_per_project,
                      "tiles_per_slide": a.tiles_per_slide, "max_tile_bytes": a.max_tile_bytes, "salt": a.salt},
        "tcga_check": tcga_out,
        "gdc_check": None if gdc is None else {"slides": len(gdc), "all_passed": True},
        "files": files,
        "total_bytes": total,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if total > a.max_total_bytes:
        raise SystemExit(f"合計 {total:,} バイトが上限 {a.max_total_bytes:,} を超える")
    print(json.dumps({k: manifest[k] for k in ("tiles", "slides", "slides_by_project", "tcga_check", "gdc_check",
                                               "total_bytes")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
