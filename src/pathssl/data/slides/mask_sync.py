"""GrandQC のマスクの取得・検証・展開，索引の作成，マニフェストのマスク照合の更新（masks サブコマンドの本体）．

流れ（どの段階も再実行してよい．済んでいるものは飛ばす）:

1. Zenodo のレコードの tar 一覧（名前・大きさ・md5）を取る（``meta/zenodo_record.json`` に保存して使い回す）．
2. tar ごとの状態を判定し，手元にないものを Range 要求の並列取得で取り，md5 を確かめ，展開する
   （``.md5ok_<tar>``，``.extracted_<tar>`` の印．印のある tar は再度は触らない）．
3. 置き場の ``*_mask.png`` を数え上げて ``meta/masks_index.parquet``（SVS のファイル名 → パス，大きさ）を書く．
4. ``meta/slides.parquet`` があれば，マスクの照合と除外理由（``no_mask`` など）を更新する（通信なし）．
5. tar の状態とプロジェクトごとのマスクの網羅（大きさの照合の後）を ``meta/masks_summary.txt`` に書く．

同じ置き場への二重起動はロックで防ぐ．印のない tar が最近まで書き込まれているときは，別の取得の途中とみなして触らず，
手元にあるものだけを索引に入れて報告する（終了コード 1）．
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

from pathssl.data.core.config import Workspace
from pathssl.data.core.files import atomic_write_parquet, atomic_write_text
from pathssl.data.core.log import get_logger
from pathssl.data.core.net import NetworkError
from pathssl.data.core.progress import human_bytes
from pathssl.data.core.table import format_table
from pathssl.data.masks import archive, geometry
from pathssl.data.masks.match import MaskIndex, scan_masks
from pathssl.data.slides.manifest import refresh_masks

_log = get_logger("masks")


@dataclass
class MasksResult:
    statuses: list[archive.TarStatus]
    index: MaskIndex
    slides: pd.DataFrame | None  # 照合を更新したときの slides.parquet
    summary: str
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def _select(files: list[archive.RecordFile], only: list[str] | None) -> list[archive.RecordFile]:
    if not only:
        return files
    want = {o.removesuffix(".tar") for chunk in only for o in chunk.split(",") if o}
    known = {f.stem for f in files}
    unknown = sorted(want - known)
    if unknown:
        raise SystemExit(f"レコードにない tar: {', '.join(unknown)}（あるのは {', '.join(sorted(known))}）")
    return [f for f in files if f.stem in want]


def _coverage_row(label: str, g: pd.DataFrame) -> list:
    st, has_mpp, how = g["mask_status"], g["has_mpp"], g["mask_match"]
    n_mpp, ok = int(has_mpp.sum()), int((st == "ok").sum())
    return [
        label,
        len(g),
        n_mpp,
        ok,
        int((how == "exact").sum()),
        int((how == "barcode").sum()),
        int((how == "patient").sum()),
        int((st == "ambiguous").sum()),
        int(((st == "missing") & has_mpp).sum()),
        int((st == "size_mismatch").sum()),
        f"{100.0 * ok / n_mpp:.1f}%" if n_mpp else "-",
    ]


def coverage_table(df: pd.DataFrame) -> str:
    """プロジェクトごとのマスクの網羅（名前で探し，大きさで確かめた後）．

    ``mask_ok`` は名前で見つかり大きさが合ったスライド，``coverage`` は MPP のあるスライドに対するその割合
    （MPP のないスライドはマスクの大きさを確かめられず，GrandQC のマスクもない）．
    """
    rows = [_coverage_row(proj, g) for proj, g in df.groupby("project", sort=True)]
    header = ["project", "slides", "has_mpp", "mask_ok", "exact", "barcode", "patient", "ambiguous", "no_name", "size_mismatch", "coverage"]
    return format_table(header, rows, total=_coverage_row("合計", df))


def formula_exact(df: pd.DataFrame) -> pd.Series:
    """マスクの大きさがパッチ格子の式（``pathssl.data.masks.geometry.canvas_size``）と 1 px も違わないか．照合できたスライド以外は NA．

    名前の照合は大きさの許容（16 px か 0.2%）で確かめるが，式は大きさを 1 px まで決めるので，
    割り当てたマスクが本当にそのスライドのものかの強い裏付けになる（患者 ID だけの名前の割り当てを含む）．
    """
    out = pd.Series(pd.NA, index=df.index, dtype="boolean")
    ok = df["mask_status"].eq("ok") & df["has_mpp"] & df["mask_width"].notna() & df["mask_mpp"].notna()
    for i in df.index[ok]:
        r = df.loc[i]
        mpp, mm = float(r["mpp"]), float(r["mask_mpp"])
        out[i] = (int(r["mask_width"]), int(r["mask_height"])) == (
            geometry.canvas_size(int(r["width"]), mpp, mm),
            geometry.canvas_size(int(r["height"]), mpp, mm),
        )
    return out


def build_summary(statuses: list[archive.TarStatus], index: MaskIndex, slides: pd.DataFrame | None) -> str:
    L: list[str] = ["GrandQC マスク"]
    states = Counter(s.state for s in statuses)
    L.append("  tar: " + ", ".join(f"{k} {v}" for k, v in sorted(states.items())) + f"（計 {len(statuses)} 本，{human_bytes(sum(s.size for s in statuses))}）")
    for s in statuses:
        if not s.done:
            L.append(f"    {s.name}: {s.state} {s.note}".rstrip())
    L.append(f"  置き場にある PNG: {index.n_files:,} 個（名前 {index.n_names:,} 種）")
    unusable = sum(1 for f in index.files if not f.usable)
    if unusable:
        L.append(f"  うち展開が完了していない・想定外の形式: {unusable} 個")
    dup = sum(1 for fs in index.by_name.values() if len(fs) > 1)
    if dup:
        L.append(f"  同じ名前が複数の tar にある: {dup} 種（照合ではパスの昇順で先のものを使う）")
    if slides is not None:
        L.append("")
        L.append("スライドとの照合（名前で探し，大きさで確かめた後）")
        L.append(coverage_table(slides))
        L.append("  no_name: 名前で見つからない（取得元の tar にない）．ambiguous: 患者 ID だけの名前で割り当てを決められない．")
        mm = Counter(slides["mask_mpp"].dropna())
        if mm:
            L.append("  マスクの MPP（µm/px）ごとのスライド数: " + ", ".join(f"{k:g} が {v}" for k, v in sorted(mm.items(), reverse=True)))
        fx = formula_exact(slides)
        known = fx.notna()
        if known.any():
            by = [
                f"{k} {int((fx[known & slides['mask_match'].eq(k)] == True).sum()):,} / {int((known & slides['mask_match'].eq(k)).sum()):,}"  # noqa: E712
                for k in ("exact", "barcode", "patient")
            ]
            L.append(
                f"  マスクの大きさがパッチ格子の式（n × 512 + int(…)．pathssl.data.masks.geometry）と 1 px まで一致: {int((fx[known] == True).sum()):,} / {int(known.sum()):,} 枚"  # noqa: E712
                f"（照合の種類ごと: {'，'.join(by)}）"
            )
    L.append("")
    return "\n".join(L)


def run_masks(
    ws: Workspace,
    *,
    only: list[str] | None = None,
    download: bool = True,
    extract: bool = True,
    verify: bool = False,
    refresh: bool = True,
    refresh_record: bool = False,
    connections: int | None = None,
    fetch: archive.Fetcher | None = None,
) -> MasksResult:
    cfg = ws.cfg
    dl = cfg.at("masks.download")
    api = cfg.at("masks.zenodo_api", archive.ZENODO_API)
    problems: list[str] = []
    with archive.masks_lock(ws.masks_dir):
        files: list[archive.RecordFile] = []
        try:
            record = archive.fetch_record(cfg.at("masks.zenodo_record"), ws.meta / "zenodo_record.json", api=api, refresh=refresh_record)
            files = _select(archive.parse_record(record, api=api), only)
        except NetworkError as e:
            problems.append(f"Zenodo のレコードを取れない: {e}（手元にあるものだけを索引に入れる）")
            _log.warning(problems[-1])
        statuses = archive.sync_tars(
            ws.masks_dir,
            files,
            download=download,
            extract=extract,
            verify=verify,
            connections=int(connections or dl["connections"]),
            chunk=int(dl["chunk_bytes"]),
            tries=int(dl["tries"]),
            timeout=float(dl["timeout_s"]),
            busy_s=float(dl["busy_s"]),
            fetch=fetch,
        )
        for s in statuses:
            if s.done or (s.state == "verified" and not extract):
                continue
            problems.append(f"{s.name}: {s.state} {s.note}".rstrip())
        index = scan_masks(ws.masks_dir)
        atomic_write_parquet(archive.index_frame(index), ws.meta / "masks_index.parquet")
        _log.info("索引を書いた: PNG %d 個（名前 %d 種）", index.n_files, index.n_names)
        slides = None
        if refresh:
            if ws.slides_parquet.exists():
                slides = refresh_masks(ws, index, quiet=True)
            else:
                _log.info("%s がないので，マスクの照合の更新は飛ばす（manifest を先に実行する）", ws.slides_parquet)
    summary = build_summary(statuses, index, slides)
    atomic_write_text(ws.meta / "masks_summary.txt", summary + "\n")
    return MasksResult(statuses, index, slides, summary, problems)
