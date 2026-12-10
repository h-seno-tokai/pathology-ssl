"""plan サブコマンドの本体．候補タイルの組織割合を数え，倍率ごとの枚数の割り当て（水位法）とスライド内の選択を決める．

``<work-dir>/plan`` の下に書く．流れは次の 3 段．

1. scan: スライドごとに GrandQC マスクを読み，目標 MPP（``tiles.targets``）ごとの候補（レベル 0 で重ならない正方形の格子）に
   入る組織・アーチファクトの画素数を数える（``scan/<slide_id>.npz``）．プロセスプールで並列に行い，設定が同じで済んだスライドは
   読み直さない．
2. allocate: 組織の割合が ``tiles.min_tissue_frac`` 以上の候補の数 ``n_s`` を集め，事前学習のスライドについて倍率ごとに
   「1 枚あたりの上限 c」を水位法で決める（``caps.json``）．ホールドアウトのスライドにも同じ c を使う（余りは配らない）．
3. select: スライドごとに，候補から乱数で ``min(n_s, c)``（余りをもらったスライドは +1）枚を選んで
   ``selected/<slide_id>.parquet`` に書き，件数の一覧（``summary.parquet``，``summary.txt``）を作る．

候補: 目標 MPP ``t`` の候補は一辺 ``side0 = tile * t / mpp0``（レベル 0 の px，実数）の正方形で，左上は ``x_i = round(i * side0)``
（``x_i + side0 <= W0`` の間．y も同じ）．``mpp0 > t * tiles.upsample_tolerance`` のスライドにはその倍率を作らない（拡大しない）．
組織の割合: 候補をマスクの座標に写した足跡 ``[round(x * r), round((x + side0) * r))``（y も同じ）の中の，値 1 の画素の割合．
倍率 ``r`` は ``pathssl.data.masks.geometry`` が決める．アーチファクト（値 2〜6）と背景（それ以外．値 0 の余白とマスクの外を含む）の割合も記録する．
マスクは 8 bit の 1 枚が 3e8 画素に及ぶので，足跡の行の境目の行だけ列ごとの画素数を累積し（``uint8`` の指示配列の列和），
候補ごとの数は列方向の累積和の差で求める．画素数の配列は全体の大きさでは作らない．

選択: 候補から一様に非復元で選ぶ．乱数は ``sha256(salt|slide_id|magcode)`` から作り，候補ごとのキー（PCG64 の生の 64 bit）の
小さい順に先頭から取る．取る枚数が増えても先に選ばれたものは変わらず（入れ子），並列のスケジュールにも依らない．
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pathssl.data.core.config import Workspace
from pathssl.data.core.files import atomic_path, atomic_write_json, atomic_write_parquet, atomic_write_text
from pathssl.data.core.hashing import sha256_hex
from pathssl.data.core.log import get_logger
from pathssl.data.core.memory import release_memory
from pathssl.data.core.progress import Progress, human_duration
from pathssl.data.core.table import format_table
from pathssl.data.masks import geometry
from pathssl.data.tiles.allocate import allocate, remainder_order, select_indices, water_fill_cap
from pathssl.data.tiles.grid import grid_counts, make_grid, target_available, tile_side_l0

_log = get_logger("plan")

SCAN_VERSION = 1
SCAN_DIR = "scan"
SELECTED_DIR = "selected"

SLIDE_COLUMNS = (
    "slide_id",
    "slide_barcode",
    "patient_id",
    "project",
    "split",
    "width",
    "height",
    "mpp",
    "mask_file",
    "mask_mpp",
    "mask_width",
    "mask_height",
    "included",
)


# --------------------------------------------------------------------------- 設定


@dataclass(frozen=True)
class PlanSettings:
    """計画に効く設定．``scan_part`` は数え上げの結果に効くもの（変わったら数え直す）．"""

    tile: int
    targets: tuple[tuple[str, float], ...]
    tolerance: float
    min_tissue_frac: float
    geometry: str
    select_salt: str
    remainder_salt: str
    totals: dict[str, int | None]

    @classmethod
    def from_config(cls, cfg) -> PlanSettings:
        totals = {k: (None if v is None else int(v)) for k, v in cfg.at("allocation.totals").items()}
        return cls(
            tile=int(cfg.at("tiles.size")),
            targets=tuple((c, float(t)) for c, t in cfg.targets),
            tolerance=float(cfg.at("tiles.upsample_tolerance")),
            min_tissue_frac=float(cfg.at("tiles.min_tissue_frac")),
            geometry=str(cfg.at("masks.geometry", "patch_grid")),
            select_salt=str(cfg.at("selection.salt")),
            remainder_salt=str(cfg.at("allocation.remainder_salt")),
            totals=totals,
        )

    def scan_part(self) -> dict[str, Any]:
        return {"version": SCAN_VERSION, "tile": self.tile, "targets": [[c, t] for c, t in self.targets], "tolerance": self.tolerance, "geometry": self.geometry}

    def codes(self) -> list[str]:
        return [c for c, _ in self.targets]


@dataclass(frozen=True)
class ScanJob:
    slide_id: str
    mask_path: str
    mask_file: str
    width: int
    height: int
    mpp: float
    mask_mpp: float
    mask_size: tuple[int, int] | None
    out_path: str
    signature: str
    scan: dict[str, Any]  # PlanSettings.scan_part()


def scan_signature(slide: dict[str, Any], mask_bytes: int | None, scan: dict[str, Any]) -> str:
    """数え上げの結果が変わる入力（スライドの大きさ・MPP，マスクの場所・大きさ，設定）のハッシュ．"""
    key = {
        "scan": scan,
        "w": int(slide["width"]),
        "h": int(slide["height"]),
        "mpp": float(slide["mpp"]),
        "mask": slide["mask_file"],
        "mask_mpp": float(slide["mask_mpp"]),
        "mask_wh": [int(slide["mask_width"]), int(slide["mask_height"])],
        "mask_bytes": mask_bytes,
    }
    return sha256_hex(json.dumps(key, sort_keys=True))


# --------------------------------------------------------------------------- 数え上げ（ワーカー）


def _reset_peak_rss() -> None:
    try:
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")
    except OSError:
        pass


def _peak_rss_mb() -> float:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except (OSError, ValueError):
        pass
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _meta_array(meta: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8)


def read_scan_meta(path: str | os.PathLike) -> dict[str, Any] | None:
    """数え上げの結果ファイルのメタ情報．読めなければ None．"""
    try:
        with np.load(path, allow_pickle=False) as z:
            return json.loads(bytes(z["meta"]).decode("utf-8"))
    except (OSError, ValueError, KeyError, EOFError):
        return None


def scan_is_current(path: str | os.PathLike, signature: str) -> bool:
    meta = read_scan_meta(path)
    return bool(meta and meta.get("version") == SCAN_VERSION and meta.get("signature") == signature)


def scan_slide(job: ScanJob) -> dict[str, Any]:
    """1 枚のスライドの候補の画素数を数えて ``scan/<slide_id>.npz`` に書く（ワーカーで実行）．例外は結果の ``status`` に入れて返す．"""
    t_all = time.perf_counter()
    _reset_peak_rss()
    res: dict[str, Any] = {"slide_id": job.slide_id, "status": "ok", "error": ""}
    try:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None  # 取得時に md5 を確かめたマスクだけを読む
        t0 = time.perf_counter()
        with Image.open(job.mask_path) as im:
            if im.mode != "L":
                raise ValueError(f"マスクが 8 bit グレースケールでない（{im.mode}）")
            mask_w, mask_h = im.size
            if job.mask_size is not None and (mask_w, mask_h) != tuple(job.mask_size):
                raise ValueError(f"マスクの大きさ {mask_w}x{mask_h} がマニフェストの {job.mask_size[0]}x{job.mask_size[1]} と違う")
            im.load()
            t_decode = time.perf_counter() - t0
            geom = geometry.mask_geometry(
                job.width, job.height, job.mpp, job.mask_mpp, actual_size=(mask_w, mask_h), mode=job.scan["geometry"]
            )
            tile, tol = int(job.scan["tile"]), float(job.scan["tolerance"])
            targets = [(c, float(t)) for c, t in job.scan["targets"]]
            grids = [
                make_grid(c, t, tile=tile, mpp0=job.mpp, width=job.width, height=job.height, scale=geom.scale)
                for c, t in targets
                if target_available(job.mpp, t, tol)
            ]
            t1 = time.perf_counter()
            counts, vmax = grid_counts(lambda y0, y1: np.asarray(im.crop((0, y0, mask_w, y1))), mask_w, mask_h, grids)
            t_count = time.perf_counter() - t1
        meta = {
            "version": SCAN_VERSION,
            "signature": job.signature,
            "slide_id": job.slide_id,
            "width": job.width,
            "height": job.height,
            "mpp": job.mpp,
            "mask_file": job.mask_file,
            "mask_mpp": job.mask_mpp,
            "mask_size": [mask_w, mask_h],
            "geometry": {
                "mode": geom.mode,
                "scale": geom.scale,
                "patch_l0": geom.patch_l0,
                "valid": [geom.valid_w, geom.valid_h],
                "canvas": [geom.canvas_w, geom.canvas_h],
                "exact": geom.exact,
            },
            "tile": tile,
            "vmax": vmax,
            "grids": {
                c: {
                    "target": t,
                    "available": target_available(job.mpp, t, tol),
                    "side0": next((g.side0 for g in grids if g.code == c), tile_side_l0(tile, t, job.mpp)),
                    "n_x": next((g.n_x for g in grids if g.code == c), 0),
                    "n_y": next((g.n_y for g in grids if g.code == c), 0),
                }
                for c, t in targets
            },
        }
        arrays: dict[str, np.ndarray] = {}
        for g in grids:
            tissue, artifact = counts[g.code]
            arrays.update(
                {
                    f"{g.code}_tissue": tissue,
                    f"{g.code}_artifact": artifact,
                    f"{g.code}_xs": g.xs,
                    f"{g.code}_ys": g.ys,
                    f"{g.code}_xa": g.xa,
                    f"{g.code}_xb": g.xb,
                    f"{g.code}_ya": g.ya,
                    f"{g.code}_yb": g.yb,
                }
            )
        res.update(decode_s=round(t_decode, 3), count_s=round(t_count, 3), vmax=vmax, geometry=meta["geometry"])
        meta["seconds"] = {"decode": res["decode_s"], "count": res["count_s"]}
        meta["peak_rss_mb"] = round(_peak_rss_mb(), 1)
        with atomic_path(job.out_path) as tmp:
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, meta=_meta_array(meta), **arrays)
    except Exception as e:  # noqa: BLE001  1 枚の失敗で全体を止めない（結果に記録して再実行で再試行）
        res.update(status="failed", error=f"{type(e).__name__}: {e}")
    res["total_s"] = round(time.perf_counter() - t_all, 3)
    res["peak_rss_mb"] = round(_peak_rss_mb(), 1)
    release_memory()
    return res


# --------------------------------------------------------------------------- 候補の集計・選択（ワーカー）


def candidate_arrays(z, code: str, min_frac: float) -> dict[str, np.ndarray] | None:
    """格子のコードごとの候補（組織の割合が ``min_frac`` 以上）．格子がなければ None．

    戻り値: ``area``（足跡の画素数），``tissue``，``artifact``（いずれも ``[n_y, n_x]``），``frac``（組織の割合，float64），
    ``cand``（候補の平坦な番号 ``iy * n_x + ix`` の昇順）．
    """
    if f"{code}_tissue" not in z.files:
        return None
    tissue = z[f"{code}_tissue"].astype(np.int64)
    artifact = z[f"{code}_artifact"].astype(np.int64)
    area = np.outer(z[f"{code}_yb"] - z[f"{code}_ya"], z[f"{code}_xb"] - z[f"{code}_xa"]).astype(np.int64)
    frac = np.divide(tissue, area, out=np.zeros(area.shape, dtype=np.float64), where=area > 0)
    cand = np.flatnonzero((frac >= min_frac).ravel())
    return {"area": area, "tissue": tissue, "artifact": artifact, "frac": frac, "cand": cand}


def count_slide(args: tuple[str, float]) -> dict[str, Any]:
    """候補の数 ``n_s`` を数える（ワーカーで実行）．"""
    path, min_frac = args
    meta = read_scan_meta(path)
    if meta is None:
        return {"ok": False}
    n_cand: dict[str, int] = {}
    with np.load(path, allow_pickle=False) as z:
        for code in meta["grids"]:
            ca = candidate_arrays(z, code, min_frac)
            n_cand[code] = 0 if ca is None else int(len(ca["cand"]))
    release_memory()
    return {"ok": True, "meta": meta, "n_cand": n_cand}


SELECTED_COLUMNS = (
    "magcode",
    "target_mpp",
    "x",
    "y",
    "side0",
    "ix",
    "iy",
    "tissue_px",
    "artifact_px",
    "area_px",
    "tissue_frac",
    "artifact_frac",
    "background_frac",
)


@dataclass(frozen=True)
class SelectJob:
    slide_id: str
    scan_path: str
    out_path: str
    min_frac: float
    salt: str
    quota: dict[str, int]  # コード -> 選ぶ枚数
    codes: tuple[str, ...]


def select_slide(job: SelectJob) -> dict[str, Any]:
    """候補から ``quota`` の枚数を選び，``selected/<slide_id>.parquet`` に書く（ワーカーで実行）．"""
    meta = read_scan_meta(job.scan_path)
    if meta is None:
        return {"slide_id": job.slide_id, "ok": False, "n_sel": {}}
    frames = []
    n_sel: dict[str, int] = {}
    with np.load(job.scan_path, allow_pickle=False) as z:
        for code in job.codes:
            ca = candidate_arrays(z, code, job.min_frac)
            k = int(job.quota.get(code, 0))
            if ca is None or k <= 0 or len(ca["cand"]) == 0:
                n_sel[code] = 0
                continue
            chosen = select_indices(job.salt, job.slide_id, code, ca["cand"], k)
            n_x = ca["frac"].shape[1]
            iy, ix = np.divmod(chosen, n_x)
            xs, ys = z[f"{code}_xs"], z[f"{code}_ys"]
            area = ca["area"].ravel()[chosen]
            tissue = ca["tissue"].ravel()[chosen]
            artifact = ca["artifact"].ravel()[chosen]
            background = area - tissue - artifact
            g = meta["grids"][code]
            frames.append(
                pd.DataFrame(
                    {
                        "magcode": code,
                        "target_mpp": float(g["target"]),
                        "x": xs[ix],
                        "y": ys[iy],
                        "side0": float(g["side0"]),
                        "ix": ix.astype(np.int32),
                        "iy": iy.astype(np.int32),
                        "tissue_px": tissue.astype(np.int32),
                        "artifact_px": artifact.astype(np.int32),
                        "area_px": area.astype(np.int32),
                        "tissue_frac": (tissue / area).astype(np.float32),
                        "artifact_frac": (artifact / area).astype(np.float32),
                        "background_frac": (background / area).astype(np.float32),
                    }
                )
            )
            n_sel[code] = int(len(chosen))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame({c: pd.Series(dtype=_EMPTY_DTYPES[c]) for c in SELECTED_COLUMNS})
    atomic_write_parquet(df[list(SELECTED_COLUMNS)], job.out_path)
    release_memory()
    return {"slide_id": job.slide_id, "ok": True, "n_sel": n_sel}


_EMPTY_DTYPES = {
    "magcode": "str",
    "target_mpp": "float64",
    "x": "int64",
    "y": "int64",
    "side0": "float64",
    "ix": "int32",
    "iy": "int32",
    "tissue_px": "int32",
    "artifact_px": "int32",
    "area_px": "int32",
    "tissue_frac": "float32",
    "artifact_frac": "float32",
    "background_frac": "float32",
}


# --------------------------------------------------------------------------- プール


def run_pool(fn: Callable[[Any], Any], jobs: Sequence[Any], workers: int, on_result: Callable[[Any, Any], None]) -> None:
    """``fn(job)`` を ``workers`` プロセスで実行し，結果が出るたび ``on_result(job, result)`` を呼ぶ．``workers <= 1`` は同じプロセスで順に．

    プロセスは ``spawn`` で起こす（numpy・PIL を持つ親を複製しない）．ワーカーは入れ替えない: ``max_tasks_per_child`` を付けると，
    ワーカーが全員その件数に達したところで残りの仕事が止まる（Python 3.12 で確認）．メモリはタスクごとに ``release_memory`` で返す．
    ワーカーが落ちたとき（メモリ不足など）は ``BrokenProcessPool`` で止まる．数え上げの済んだ分は残るので再実行すれば続きから進む．
    """
    if not jobs:
        return
    if workers <= 1:
        for job in jobs:
            on_result(job, fn(job))
        return
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futures = {ex.submit(fn, job): job for job in jobs}
        for fu in as_completed(futures):
            on_result(futures[fu], fu.result())


# --------------------------------------------------------------------------- スライド表


def selected_path(ws: Workspace, slide_id: str) -> Path:
    """スライドの選んだタイルの Parquet（``<work-dir>/plan/selected/<slide_id>.parquet``）．"""
    return ws.plan / SELECTED_DIR / f"{slide_id}.parquet"


def load_selected(ws: Workspace, slide_id: str) -> pd.DataFrame:
    """スライドの選んだタイル（列は ``SELECTED_COLUMNS``．``(magcode, iy, ix)`` の順）．"""
    return pd.read_parquet(selected_path(ws, slide_id))


def load_caps(ws: Workspace) -> dict[str, Any]:
    """``caps.json``（倍率ごとの総数・上限・余りなど）．"""
    return json.loads((ws.plan / "caps.json").read_text(encoding="utf-8"))


def load_slides(path: Path, projects: list[str] | None, limit: int | None = None) -> pd.DataFrame:
    """対象のスライド（``included``）の表．``projects`` で絞り，``limit`` なら先頭から（バーコード順）その枚数だけ．"""
    df = pd.read_parquet(path)
    missing = [c for c in SLIDE_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} に列がない: {missing}（manifest を作り直す）")
    df = df[df["included"].astype(bool)]
    if projects:
        df = df[df["project"].isin(projects)]
    needed = ["width", "height", "mpp", "mask_file", "mask_mpp", "mask_width", "mask_height", "split"]
    bad = df[df[needed].isna().any(axis=1)]
    if len(bad):
        raise SystemExit(f"included なのに {needed} のどれかが欠けているスライドが {len(bad)} 枚ある（例 {bad['slide_id'].iloc[0]}）．manifest を作り直す")
    df = df.sort_values("slide_id", kind="stable").reset_index(drop=True)
    if limit:
        df = df.head(limit)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- 全体


@dataclass
class PlanResult:
    caps: dict[str, Any]
    summary: pd.DataFrame
    failures: list[dict[str, Any]]


def scan_jobs(ws: Workspace, slides: pd.DataFrame, settings: PlanSettings, *, rescan: bool) -> tuple[list[ScanJob], int]:
    """数え直すスライドのジョブ（大きなマスクを先に）と，済んでいて読み飛ばす枚数．"""
    scan = settings.scan_part()
    out_dir = ws.plan / SCAN_DIR
    jobs: list[ScanJob] = []
    skipped = 0
    for rec in slides.to_dict("records"):
        mask_path = ws.masks_dir / rec["mask_file"]
        try:
            mask_bytes = mask_path.stat().st_size
        except OSError:
            mask_bytes = None
        sig = scan_signature(rec, mask_bytes, scan)
        out_path = out_dir / f"{rec['slide_id']}.npz"
        if not rescan and out_path.exists() and scan_is_current(out_path, sig):
            skipped += 1
            continue
        jobs.append(
            ScanJob(
                slide_id=rec["slide_id"],
                mask_path=str(mask_path),
                mask_file=rec["mask_file"],
                width=int(rec["width"]),
                height=int(rec["height"]),
                mpp=float(rec["mpp"]),
                mask_mpp=float(rec["mask_mpp"]),
                mask_size=(int(rec["mask_width"]), int(rec["mask_height"])),
                out_path=str(out_path),
                signature=sig,
                scan=scan,
            )
        )
    jobs.sort(key=lambda j: -((j.mask_size or (0, 0))[0] * (j.mask_size or (0, 0))[1]))
    return jobs, skipped


def run_scan(ws: Workspace, slides: pd.DataFrame, settings: PlanSettings, *, workers: int, rescan: bool = False) -> list[dict[str, Any]]:
    """数え上げを実行する．戻り値は失敗したスライドの記録．"""
    jobs, skipped = scan_jobs(ws, slides, settings, rescan=rescan)
    _log.info("scan: スライド %d 枚（数える %d，済み %d），プロセス %d", len(slides), len(jobs), skipped, workers)
    failures: list[dict[str, Any]] = []
    if not jobs:
        return failures
    pg = Progress(len(jobs), label="scan", path=ws.logs / "plan-progress.json", milestones=(25, 50, 75, 100), log=_log, log_every_s=30.0)
    peak = {"rss": 0.0}

    def on_result(job: ScanJob, res: dict[str, Any]) -> None:
        peak["rss"] = max(peak["rss"], float(res.get("peak_rss_mb", 0)))
        if res["status"] != "ok":
            failures.append(res)
            _log.warning("scan 失敗 %s（%s）: %s", job.slide_id, job.mask_file, res["error"])
        pg.advance(1, failed=res["status"] != "ok")

    run_pool(scan_slide, jobs, workers, on_result)
    pg.finish()
    _log.info("scan 完了: %d 枚（失敗 %d），ワーカーのメモリの最大 %.0f MB", len(jobs), len(failures), peak["rss"])
    return failures


def collect_counts(ws: Workspace, slides: pd.DataFrame, settings: PlanSettings, *, workers: int) -> dict[str, dict[str, Any]]:
    """数え上げの結果のあるスライドごとの ``{"meta": ..., "n_cand": {コード: 枚数}}``．"""
    out_dir = ws.plan / SCAN_DIR
    jobs = [(str(out_dir / f"{sid}.npz"), settings.min_tissue_frac) for sid in slides["slide_id"]]
    sids = list(slides["slide_id"])
    results: dict[str, dict[str, Any]] = {}
    index = {job[0]: sid for job, sid in zip(jobs, sids)}

    def on_result(job: tuple[str, float], res: dict[str, Any]) -> None:
        if res.get("ok"):
            results[index[job[0]]] = {"meta": res["meta"], "n_cand": res["n_cand"]}

    run_pool(count_slide, [j for j in jobs if os.path.exists(j[0])], workers, on_result)
    return results


def compute_caps(slides: pd.DataFrame, counts: dict[str, dict[str, Any]], settings: PlanSettings) -> tuple[dict[str, Any], dict[str, dict[str, int]]]:
    """倍率ごとの上限・余りと，スライドごとの選ぶ枚数（``{slide_id: {コード: 枚数}}``）．"""
    pre = slides[slides["split"] == "pretrain"]
    quotas: dict[str, dict[str, int]] = {sid: {} for sid in slides["slide_id"]}
    caps: dict[str, Any] = {}
    for code, target in settings.targets:
        total = settings.totals.get(code)
        pre_ids = [sid for sid in pre["slide_id"] if sid in counts]
        n_pre = np.array([counts[sid]["n_cand"].get(code, 0) for sid in pre_ids], dtype=np.int64)
        cap, rem = water_fill_cap(n_pre, total)
        order = remainder_order(pre_ids, code, settings.remainder_salt)
        alloc = allocate(n_pre, cap, rem, order)
        for sid, a in zip(pre_ids, alloc):
            quotas[sid][code] = int(a)
        hold_ids = [sid for sid in slides.loc[slides["split"] == "holdout", "slide_id"] if sid in counts]
        n_hold = np.array([counts[sid]["n_cand"].get(code, 0) for sid in hold_ids], dtype=np.int64)
        alloc_h = allocate(n_hold, cap, 0, [])
        for sid, a in zip(hold_ids, alloc_h):
            quotas[sid][code] = int(a)
        n_avail = int((n_pre > 0).sum())
        caps[code] = {
            "target_mpp": target,
            "total": total,
            "cap": cap,
            "all_candidates": total is None,
            "remainder": rem,
            "pretrain": {
                "n_slides": len(pre_ids),
                "n_slides_with_candidates": n_avail,
                "candidates": int(n_pre.sum()),
                "assigned": int(alloc.sum()),
                "shortfall": None if total is None else int(max(total - int(alloc.sum()), 0)),
                "n_capped": 0 if cap is None else int((n_pre > cap).sum()),
            },
            "holdout": {
                "n_slides": len(hold_ids),
                "n_slides_with_candidates": int((n_hold > 0).sum()),
                "candidates": int(n_hold.sum()),
                "assigned": int(alloc_h.sum()),
            },
        }
    return caps, quotas


def build_summary_frame(slides: pd.DataFrame, counts: dict[str, dict[str, Any]], quotas: dict[str, dict[str, int]], n_sel: dict[str, dict[str, int]], status: dict[str, str], settings: PlanSettings) -> pd.DataFrame:
    """スライドごとの計画の一覧（1 スライド 1 行）．"""
    rows = []
    for rec in slides.to_dict("records"):
        sid = rec["slide_id"]
        c = counts.get(sid)
        meta = c["meta"] if c else None
        row: dict[str, Any] = {
            "slide_id": sid,
            "slide_barcode": rec["slide_barcode"],
            "patient_id": rec["patient_id"],
            "project": rec["project"],
            "split": rec["split"],
            "width": int(rec["width"]),
            "height": int(rec["height"]),
            "mpp": float(rec["mpp"]),
            "mask_file": rec["mask_file"],
            "mask_mpp": float(rec["mask_mpp"]),
            "plan_status": status.get(sid, "ok" if c else "missing"),
            "mask_w": meta["mask_size"][0] if meta else None,
            "mask_h": meta["mask_size"][1] if meta else None,
            "geometry": meta["geometry"]["mode"] if meta else None,
            "geometry_exact": meta["geometry"]["exact"] if meta else None,
            "mask_scale": meta["geometry"]["scale"] if meta else None,
            "mask_vmax": meta["vmax"] if meta else None,
            "decode_s": meta["seconds"]["decode"] if meta else None,
            "count_s": meta["seconds"]["count"] if meta else None,
            "peak_rss_mb": meta.get("peak_rss_mb") if meta else None,
        }
        for code in settings.codes():
            g = meta["grids"].get(code) if meta else None
            row[f"avail_{code}"] = bool(g["available"]) if g else False
            row[f"n_grid_{code}"] = int(g["n_x"] * g["n_y"]) if g else 0
            row[f"n_cand_{code}"] = int(c["n_cand"].get(code, 0)) if c else 0
            row[f"n_sel_{code}"] = int(n_sel.get(sid, {}).get(code, 0))
        rows.append(row)
    df = pd.DataFrame(rows)
    for col in ("mask_w", "mask_h", "mask_vmax"):
        df[col] = pd.array(df[col], dtype="Int64")
    df["geometry_exact"] = pd.array(df["geometry_exact"], dtype="boolean")
    return df


def build_text_summary(summary: pd.DataFrame, caps: dict[str, Any], settings: PlanSettings, info: dict[str, Any]) -> str:
    """人が読む要約（倍率ごとの上限・件数，プロジェクト別の件数，数え上げの時間とメモリ）．"""
    L: list[str] = ["TCGA DX 計画（候補の数え上げ・割り当て・選択）"]
    L.append(f"  作成: {info['created_at']}")
    L.append(
        f"  タイル {settings.tile} px，目標 MPP " + ", ".join(f"{c}={t}" for c, t in settings.targets)
        + f"，組織の割合 >= {settings.min_tissue_frac}，拡大の許容 {settings.tolerance}"
    )
    L.append(f"  マスクの座標: {settings.geometry}（式に合わないマスクは nominal に戻す），選択の種 {settings.select_salt}，余りの種 {settings.remainder_salt}")
    n = len(summary)
    L.append(f"  スライド {n:,} 枚（事前学習 {int((summary['split'] == 'pretrain').sum()):,}，ホールドアウト {int((summary['split'] == 'holdout').sum()):,}）")
    st = Counter(summary["plan_status"])
    L.append("  状態: " + ", ".join(f"{k} {v}" for k, v in sorted(st.items())))
    ge = summary["geometry_exact"]
    L.append(f"  マスクの大きさが式と一致: {int((ge == True).sum())} 枚，不一致: {int((ge == False).sum())} 枚，不明: {int(ge.isna().sum())} 枚")  # noqa: E712
    gm = Counter(summary["geometry"].dropna())
    L.append("  使った倍率: " + ", ".join(f"{k} {v}" for k, v in sorted(gm.items())))
    L.append("")

    L.append("[1] 倍率ごとの上限と枚数（事前学習のスライドで上限 c を決め，ホールドアウトにも同じ c）")
    rows = []
    for code, _ in settings.targets:
        c = caps[code]
        pre, hold = c["pretrain"], c["holdout"]
        rows.append(
            [
                code,
                "全部" if c["total"] is None else f"{c['total']:,}",
                "-" if c["cap"] is None else f"{c['cap']:,}",
                c["remainder"],
                f"{pre['n_slides_with_candidates']:,}",
                f"{pre['candidates']:,}",
                f"{pre['assigned']:,}",
                "-" if pre["shortfall"] is None else f"{pre['shortfall']:,}",
                f"{pre['n_capped']:,}",
                f"{hold['n_slides_with_candidates']:,}",
                f"{hold['candidates']:,}",
                f"{hold['assigned']:,}",
            ]
        )
    L.append(format_table(["magcode", "total", "cap", "余り", "pre_slides", "pre_cand", "pre_assigned", "shortfall", "pre_capped", "hold_slides", "hold_cand", "hold_assigned"], rows))
    L.append("")

    L.append("[2] スライドあたりの候補の数（組織の割合 >= 下限．その倍率を作れるスライドだけ）")
    rows = []
    for code, _ in settings.targets:
        v = summary.loc[summary[f"avail_{code}"] & (summary["plan_status"] == "ok"), f"n_cand_{code}"]
        g = summary.loc[summary[f"avail_{code}"] & (summary["plan_status"] == "ok"), f"n_grid_{code}"]
        rows.append(
            [code, f"{len(v):,}", f"{g.mean():,.0f}" if len(v) else "-", f"{v.mean():,.0f}" if len(v) else "-", f"{v.median():,.0f}" if len(v) else "-",
             f"{v.quantile(0.05):,.0f}" if len(v) else "-", f"{v.quantile(0.95):,.0f}" if len(v) else "-", f"{v.max():,}" if len(v) else "-"]
        )
    L.append(format_table(["magcode", "slides", "grid_mean", "cand_mean", "cand_median", "p05", "p95", "max"], rows))
    L.append("")

    L.append("[3] プロジェクト別の選んだ枚数（事前学習 / ホールドアウト）")
    header = ["project", "slides"] + [f"{c}" for c in settings.codes()]
    rows = []
    for proj, g in summary.groupby("project", sort=True):
        r: list[Any] = [proj, len(g)]
        for code in settings.codes():
            a = int(g.loc[g["split"] == "pretrain", f"n_sel_{code}"].sum())
            b = int(g.loc[g["split"] == "holdout", f"n_sel_{code}"].sum())
            r.append(f"{a:,} / {b:,}")
        rows.append(r)
    tot: list[Any] = ["合計", n]
    for code in settings.codes():
        tot.append(f"{int(summary.loc[summary['split'] == 'pretrain', f'n_sel_{code}'].sum()):,} / {int(summary.loc[summary['split'] == 'holdout', f'n_sel_{code}'].sum()):,}")
    L.append(format_table(header, rows, total=tot))
    L.append("")

    L.append("[4] 数え上げの時間とメモリ（スライド 1 枚あたり）")
    dec, cnt, rss = summary["decode_s"].dropna(), summary["count_s"].dropna(), summary["peak_rss_mb"].dropna()
    if len(dec):
        L.append(f"  PNG の読み込み: 平均 {dec.mean():.2f} s，最大 {dec.max():.2f} s／数え上げ: 平均 {cnt.mean():.2f} s，最大 {cnt.max():.2f} s")
        L.append(f"  プロセスのメモリの最大（スライドごと）: 中央値 {rss.median():,.0f} MB，最大 {rss.max():,.0f} MB")
    L.append("")
    return "\n".join(L)


def check_scope(ws: Workspace, slides: pd.DataFrame, *, limit: int | None, force: bool) -> bool:
    """既にある計画（``caps.json``）が別のスライドの集合のものなら，上書きを断る（``force`` なら通す）．

    別の集合とは，プロジェクトの集合が違う，または ``limit`` で絞ったのに枚数が違うこと．絞った試運転が全体の計画の
    ``caps.json``・``selected/``・``summary.*`` を黙って書き換えるのを防ぐ．戻り値は，既存の計画と同じ集合か，計画がまだないか
    （真のときだけ，対象から外れたスライドの選択ファイルを消してよい）．
    """
    path = ws.plan / "caps.json"
    if not path.exists():
        return True
    try:
        prev = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    cur = sorted(slides["project"].unique())
    same = prev.get("projects") == cur and (limit is None or prev.get("n_slides") == len(slides))
    if same:
        return True
    if not force:
        raise SystemExit(
            f"{path} は別のスライドの集合（{len(prev.get('projects') or [])} プロジェクト，{prev.get('n_slides')} 枚）の計画で，"
            f"今回は {len(cur)} プロジェクト，{len(slides)} 枚．上書きすると上限と選択が変わる．"
            "別の --work-dir に書くか，上書きしてよいなら --force を付ける"
        )
    _log.warning("別のスライドの集合の計画を --force で上書きする（%s）", path)
    return False


def remove_stale_selected(ws: Workspace, slides: pd.DataFrame) -> int:
    """対象から外れたスライド（manifest で除外された，など）の ``selected/<slide_id>.parquet`` を消す．消した数を返す．"""
    keep = set(slides["slide_id"])
    stale = [p for p in (ws.plan / SELECTED_DIR).glob("*.parquet") if p.stem not in keep]
    for p in stale:
        p.unlink(missing_ok=True)
    return len(stale)


def run_plan(
    ws: Workspace,
    *,
    slides_path: Path | None = None,
    projects: list[str] | None = None,
    limit: int | None = None,
    workers: int | None = None,
    rescan: bool = False,
    scan: bool = True,
    allow_failures: bool = False,
    force: bool = False,
) -> PlanResult:
    t0 = time.time()
    settings = PlanSettings.from_config(ws.cfg)
    workers = int(workers if workers is not None else ws.cfg.at("plan.workers", 24))
    slides = load_slides(slides_path or ws.slides_parquet, projects, limit)
    if not len(slides):
        raise SystemExit("対象のスライドが 0 枚（--projects の綴りと manifest の included を確認する）")
    _log.info("plan: スライド %d 枚（%s）", len(slides), ",".join(sorted(slides["project"].unique())) if projects else "全プロジェクト")
    pdir = ws.plan
    same_scope = check_scope(ws, slides, limit=limit, force=force)
    pdir.mkdir(parents=True, exist_ok=True)

    failures: list[dict[str, Any]] = []
    if scan:
        failures = run_scan(ws, slides, settings, workers=workers, rescan=rescan)
        if failures and not allow_failures:
            _log.error("scan に失敗したスライドが %d 枚ある．直して再実行するか --allow-failures で（候補 0 として）進める", len(failures))
            return PlanResult({}, pd.DataFrame(), failures)
    status = {f["slide_id"]: "failed" for f in failures}

    t1 = time.time()
    counts = collect_counts(ws, slides, settings, workers=workers)
    missing = [sid for sid in slides["slide_id"] if sid not in counts]
    if missing and not failures:
        _log.warning("scan の結果がないスライドが %d 枚ある（--no-scan で数え上げを飛ばしたか，ファイルが読めない）", len(missing))
    _log.info("候補を集計した（%s）", human_duration(time.time() - t1))

    caps, quotas = compute_caps(slides, counts, settings)
    for code, c in caps.items():
        _log.info(
            "%s: 総数 %s，上限 c=%s，余り %d，事前学習 候補 %s → 割り当て %s，ホールドアウト 割り当て %s",
            code, c["total"], c["cap"], c["remainder"], f"{c['pretrain']['candidates']:,}", f"{c['pretrain']['assigned']:,}", f"{c['holdout']['assigned']:,}",
        )

    codes = tuple(settings.codes())
    jobs = [
        SelectJob(sid, str(pdir / SCAN_DIR / f"{sid}.npz"), str(selected_path(ws, sid)), settings.min_tissue_frac, settings.select_salt, quotas.get(sid, {}), codes)
        for sid in slides["slide_id"]
        if sid in counts
    ]
    n_sel: dict[str, dict[str, int]] = {}
    pg = Progress(len(jobs), label="select", milestones=(25, 50, 75, 100), log=_log, log_every_s=30.0)

    def on_selected(job: SelectJob, res: dict[str, Any]) -> None:
        if res["ok"]:
            n_sel[job.slide_id] = res["n_sel"]
        else:
            status[job.slide_id] = "failed"
        pg.advance(1)

    run_pool(select_slide, jobs, workers, on_selected)
    pg.finish()
    if same_scope and limit is None:
        n_stale = remove_stale_selected(ws, slides)
        if n_stale:
            _log.info("対象から外れたスライドの選択ファイルを %d 個消した", n_stale)

    summary = build_summary_frame(slides, counts, quotas, n_sel, status, settings)
    info = {"created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    caps_doc = {
        "version": 1,
        "created_at": info["created_at"],
        "settings": {
            "tile": settings.tile,
            "targets": {c: t for c, t in settings.targets},
            "upsample_tolerance": settings.tolerance,
            "min_tissue_frac": settings.min_tissue_frac,
            "mask_geometry": settings.geometry,
            "select_salt": settings.select_salt,
            "remainder_salt": settings.remainder_salt,
        },
        "n_slides": int(len(slides)),
        "projects": sorted(slides["project"].unique()),
        "targets": caps,
    }
    atomic_write_json(pdir / "caps.json", caps_doc)
    atomic_write_parquet(summary, pdir / "summary.parquet")
    text = build_text_summary(summary, caps, settings, info)
    atomic_write_text(pdir / "summary.txt", text + "\n")
    _log.info("計画を書いた: %s（%s）", pdir, human_duration(time.time() - t0))
    print(text)
    return PlanResult(caps_doc, summary, failures)
