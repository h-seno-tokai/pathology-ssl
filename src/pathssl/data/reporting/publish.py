"""公開用のコピー（publish サブコマンドの本体）．小さなメタデータだけを ``--publish-dir`` にコピーする（シャードや生データは決してコピーしない）．

コピーするもの（作業ディレクトリ → 公開先）:

    slides.parquet                      → slides.parquet            （スライドごとの表: マニフェスト + 実行の結果）
    plan/caps.json                      → caps.json                 （倍率ごとの上限）
    plan/summary.parquet，summary.txt   → plan_summary.parquet，plan_summary.txt
    meta/manifest.json                  → manifest.json             （GDC・IDC の版，除外の集計）
    tiles/<split>/<magcode>/b*.parquet  → 同じ相対パス
    reports/<名前>/ の全ファイル        → 同じ相対パス

``--pilot`` は試運転の出力（``<work-dir>/pilot``）を対象にする．シャード・生データ・一時出力・状態・タイル画像などの拡張子は断り，
大きすぎるファイル（既定 200 MB 超）は飛ばす．公開先が出力の根の中（シャードなどの下）なら止まる．
同じ大きさで新しいファイルがあれば，コピーし直さない．公開先には，データの出典とライセンスを書いた ``NOTICE.md`` を毎回置く
（TCGA のスライドは IDC が CC BY 3.0 としている．GrandQC のマスクは CC BY-NC-SA 4.0 で，マスクを重ねた報告の画像とマスクから求めた列も同じ条件）．
コピーする前に，テキストと Parquet の文字列の列に，この計算機のパス（作業ディレクトリ・マスクの置き場）が書かれていないか調べ，
あれば何もコピーしない（終了コード 2）．
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pathssl.data.core.files import atomic_path, atomic_write_text
from pathssl.data.core.layout import RunLayout
from pathssl.data.core.log import get_logger
from pathssl.data.core.progress import human_bytes

_log = get_logger("publish")

# 公開先に毎回書く，データの出典とライセンス（事実だけを書く）
NOTICE_NAME = "NOTICE.md"
NOTICE_TEXT = """# NOTICE

このディレクトリのメタデータ（`slides.parquet`，`tiles/` の表，`reports/` の報告など）の元になったデータの出典とライセンス．

## スライド画像

TCGA（The Cancer Genome Atlas）の診断スライド（DX）．NCI Genomic Data Commons（GDC）と NCI Imaging Data Commons（IDC）から取得した．
IDC は TCGA のスライドのコレクションを CC BY 3.0 としている．タイルの画像はこのディレクトリに含まない．

## GrandQC のマスク

組織・アーチファクトのマスクは GrandQC によるもので，Zenodo（doi:10.5281/zenodo.14041578）で CC BY-NC-SA 4.0 として公開されている（非商用に限る）．
引用: Weng Z. et al., "GrandQC: A comprehensive solution to quality control problem in digital pathology",
Nature Communications 15, 10685 (2024), doi:10.1038/s41467-024-54769-y

次のものは，このマスクから作った（改変した）ものであり，同じ条件（CC BY-NC-SA 4.0）に従う．

- マスクの値（組織・ひだ・暗い点と異物・ペン・縁と気泡・ピンぼけ・背景）を色で重ねた画像（`reports/` の `overlay_*.jpg`，`reports/misaligned/` の PNG）
- マスクから求めた列: `tissue_frac`，`artifact_frac`，`background_frac`（`tiles/` の表），`mask_*`（`slides.parquet`，`plan_summary.parquet`），`align_*`（画像の組織とマスクの一致度）
"""

# コピーしない拡張子（シャード・生データ・スライド画像・計画の途中経過）
FORBIDDEN_SUFFIXES = frozenset({".tar", ".tgz", ".gz", ".dcm", ".svs", ".tif", ".tiff", ".npz", ".part", ".pt", ".pth", ".ckpt", ".safetensors"})
# 公開先にしてはいけない，出力の根の下のディレクトリ
PROTECTED_DIRS = ("shards", "raw", "work", "state", "qc", "plan", "meta", "gdc")
DEFAULT_MAX_BYTES = 200 * 1000 * 1000


@dataclass(frozen=True)
class Item:
    src: Path
    rel: str


def collect(layout: RunLayout, ws_plan: Path, ws_meta: Path, report_names: list[str] | None = None) -> list[Item]:
    """コピーする候補の一覧（存在するものだけ）．"""
    items: list[Item] = []

    def add(src: Path, rel: str) -> None:
        if src.is_file():
            items.append(Item(src, rel))

    add(layout.slides_parquet, "slides.parquet")
    add(ws_plan / "caps.json", "caps.json")
    add(ws_plan / "summary.parquet", "plan_summary.parquet")
    add(ws_plan / "summary.txt", "plan_summary.txt")
    add(ws_meta / "manifest.json", "manifest.json")
    if layout.tiles.is_dir():
        for p in sorted(layout.tiles.rglob("*.parquet")):
            items.append(Item(p, p.relative_to(layout.root).as_posix()))
    if layout.reports.is_dir():
        for d in sorted(p for p in layout.reports.iterdir() if p.is_dir()):
            if report_names and d.name not in report_names:
                continue
            for p in sorted(d.rglob("*")):
                if p.is_file():
                    items.append(Item(p, p.relative_to(layout.root).as_posix()))
    return items


def filter_items(items: list[Item], max_bytes: int) -> tuple[list[Item], list[tuple[Item, str]]]:
    """コピーしてよいものと，飛ばすもの（理由つき）に分ける．"""
    ok, skipped = [], []
    for it in items:
        if it.src.suffix.lower() in FORBIDDEN_SUFFIXES:
            skipped.append((it, f"拡張子 {it.src.suffix} はコピーしない"))
        elif it.src.stat().st_size > max_bytes:
            skipped.append((it, f"大きすぎる（{human_bytes(it.src.stat().st_size)} > {human_bytes(max_bytes)}）"))
        else:
            ok.append(it)
    return ok, skipped


TEXT_SUFFIXES = frozenset({".md", ".txt", ".json", ".jsonl", ".csv", ".yaml", ".yml", ".log"})


def _parquet_mentions(path: Path, needles: Sequence[str]) -> str | None:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    names = [f.name for f in pf.schema_arrow if pa.types.is_string(f.type) or pa.types.is_large_string(f.type)]
    for name in names:
        for i in range(pf.num_row_groups):
            col = pf.read_row_group(i, columns=[name]).column(0)
            for needle in needles:
                if pc.any(pc.match_substring(col, needle)).as_py():
                    return needle
    return None


def find_path_leaks(items: Sequence[Item], needles: Sequence[str]) -> list[tuple[Item, str]]:
    """コピーするファイルのうち，この計算機のパス（``needles``）が書かれているもの（テキストは本文，Parquet は文字列の列を調べる．画像は調べない）．"""
    needles = [n for n in dict.fromkeys(needles) if len(n) > 1]
    leaks: list[tuple[Item, str]] = []
    for it in items:
        suffix = it.src.suffix.lower()
        found: str | None = None
        if suffix in TEXT_SUFFIXES:
            data = it.src.read_bytes()
            found = next((n for n in needles if n.encode("utf-8") in data), None)
        elif suffix == ".parquet":
            found = _parquet_mentions(it.src, needles)
        if found is not None:
            leaks.append((it, found))
    return leaks


def check_destination(dest: Path, roots: list[Path]) -> None:
    """公開先が，出力の根の下の守るべきディレクトリの中なら止まる．"""
    dest = dest.resolve()
    for root in roots:
        for name in PROTECTED_DIRS:
            p = (root / name).resolve()
            if dest == p or p in dest.parents:
                raise SystemExit(f"公開先 {dest} は {p} の中．シャードや生データのあるディレクトリには公開しない")


def write_notice(dest_root: Path) -> bool:
    """``NOTICE.md`` を書く（同じ内容が既にあれば書き直さない）．書いたら True．"""
    path = dest_root / NOTICE_NAME
    if path.is_file() and path.read_text(encoding="utf-8") == NOTICE_TEXT:
        return False
    atomic_write_text(path, NOTICE_TEXT)
    return True


def copy_item(it: Item, dest_root: Path) -> bool:
    """コピーした（既に同じものがあれば False）．"""
    dest = dest_root / it.rel
    st = it.src.stat()
    if dest.exists():
        d = dest.stat()
        if d.st_size == st.st_size and d.st_mtime >= st.st_mtime:
            return False
    with atomic_path(dest) as tmp:
        shutil.copyfile(it.src, tmp)
    os.utime(dest, (st.st_atime, st.st_mtime))
    return True


def run_publish(ws, layout: RunLayout, *, report_names: list[str] | None, max_file_mb: float, dry_run: bool) -> int:
    """コピーする一覧を作り，パスが書かれていないかを調べて，``ws.publish_dir`` にコピーする（``dry_run`` なら一覧を表示するだけ）．終了コードを返す．"""
    if ws.publish_dir is None:
        _log.error("公開先が決まらない: --publish-dir を渡すか，ローカル設定の paths.publish_dir を書く")
        return 2
    check_destination(ws.publish_dir, [layout.root, ws.root])
    items = collect(layout, ws.plan, ws.meta, report_names)
    ok, skipped = filter_items(items, int(max_file_mb * 1e6))
    for it, why in skipped:
        _log.warning("飛ばす: %s（%s）", it.rel, why)
    if not ok:
        _log.error("コピーするものがない（先に run と report を実行する）")
        return 2
    leaks = find_path_leaks(ok, [str(ws.root), str(ws.masks_dir), str(layout.root)])
    if leaks:  # 公開してはいけない，この計算機のパス．何もコピーしない
        for it, needle in leaks:
            _log.error("%s にこの計算機のパス（%s）が書かれている", it.rel, needle)
        _log.error("パスの書かれたファイルがあるので，何もコピーしない（run と report をやり直すと，表と報告のパスは置き換わる）")
        return 2
    total = sum(it.src.stat().st_size for it in ok)
    if dry_run:
        for it in ok:
            print(f"{it.rel}\t{human_bytes(it.src.stat().st_size)}")
        print(f"{NOTICE_NAME}\t{human_bytes(len(NOTICE_TEXT.encode('utf-8')))}")
        print(f"合計 {len(ok) + 1} 個，{human_bytes(total + len(NOTICE_TEXT.encode('utf-8')))}（コピーはしていない）")
        return 0
    n_copied = sum(copy_item(it, ws.publish_dir) for it in ok)
    notice = write_notice(ws.publish_dir)  # データの出典とライセンス．毎回，公開先に置く
    _log.info(
        "公開先 %s に %d 個をコピーした（%d 個は同じものが既にある，合計 %s）．%s", ws.publish_dir, n_copied, len(ok) - n_copied, human_bytes(total),
        f"{NOTICE_NAME} を書いた" if notice else f"{NOTICE_NAME} は同じ内容が既にある",
    )
    return 0
