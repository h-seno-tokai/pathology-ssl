"""run サブコマンド．取得（IDC）→ タイル化 → シャード書き出しを，バッチごとに再開可能に実行する．

    pathssl-data run --work-dir <dir> --masks-dir <dir>              # 全スライド
    pathssl-data run --work-dir <dir> --masks-dir <dir> --pilot 40   # 試運転（<dir>/pilot に同じ構成で出す）

前提: ``manifest``（スライド一覧），``masks``（マスク），``plan``（候補の割り当てと選択）が済んでいること．
試運転は plan が全スライドで決めた上限をそのまま使うので，スライドごとの振る舞いは本番と同じ．出力は別で，本番は使い回さない．
処理の流れ・再開・バッチの決め方は ``pathssl.data.pipeline.runner`` を参照．
終了コード: 0 完了，1 失敗（想定外の例外．原因は ``logs/run.log``），2 前提が足りない（manifest・plan が未実行，設定・計画の食い違い，別の run が動いている），
3 GDC のファイル待ち，4 最後まで進んだが，取り直せるかもしれない除外（download_failed・open_failed・tile_failed・tile_crashed・tile_timeout）が残っている
（警告に ``--retry-failed`` のコマンド行を出す），130 中断（Ctrl-C，SIGTERM，SIGHUP）．失敗・前提の不足・中断の理由は，標準エラーだけでなく ``logs/run.log`` にも残る．
"""

from __future__ import annotations

import argparse
import shlex

import pandas as pd

from pathssl.data.commands.common import add_common_arguments, make_workspace, program_name
from pathssl.data.core.layout import RunLayout
from pathssl.data.core.log import get_logger, setup_logging
from pathssl.data.pipeline.batches import select_pilot
from pathssl.data.pipeline.marks import already_logged
from pathssl.data.pipeline.runner import run_pipeline
from pathssl.data.pipeline.settings import RunOptions, RunSettings
from pathssl.data.pipeline.workers import interrupt_on_signals
from pathssl.data.tiles import plan

_log = get_logger("run")

REQUIRED_COLUMNS = (
    "slide_id", "slide_barcode", "patient_id", "project", "split", "file_name", "file_size", "md5sum", "source", "download_bytes", "width",
    "height", "mpp", "mask_file", "mask_mpp", "mask_width", "mask_height", "included",
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser, masks_dir=True)
    parser.add_argument("--pilot", type=int, metavar="N", help="試運転: プロジェクトで層別に決定的に選んだ N 枚を <work-dir>/pilot に出す（plan の上限は全体のものを使う）")
    parser.add_argument("--workers", type=int, help="タイル化のプロセス数（既定は設定の tiling.workers）")
    parser.add_argument("--streams", type=int, help="取得の並列接続数（既定は設定の idc.streams）")
    parser.add_argument("--max-batches", type=int, help="未完了のバッチを先頭からこの個数だけ処理して止まる")
    parser.add_argument("--dry-run", action="store_true", help="バッチの計画を表示するだけで，何も書かない")
    parser.add_argument("--allow-missing-plan", action="store_true", help="plan の選択（selected）がないスライドを除外して進める（既定は止まる）")
    parser.add_argument(
        "--retry-reason", nargs="+", metavar="REASON",
        help="--retry-failed に，これらの除外理由も加える（設定を変えたあとに mask_misaligned などを取り直すとき．--retry-failed を兼ねる）",
    )
    parser.add_argument(
        "--allow-recipe-change", action="store_true",
        help="タイル化・位置合わせの設定（JPEG の品質，位置合わせの基準など）が，計画を作ったときと違っていても続ける（以後のバッチだけ出力の中身が変わる．新しい設定は記録する）",
    )
    parser.add_argument(
        "--retry-failed", action="store_true",
        help="完了したバッチで取得・読み出しに失敗して除外したスライド（download_failed，open_failed，tile_failed，tile_crashed，tile_timeout）を，新しいバッチにして取り直す",
    )


def load_inputs(ws, layout: RunLayout, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """対象のスライドの表，取得するインスタンスの表，``slides.parquet`` に載せる行，plan がなくて除外するスライドの ID．

    前提が足りなければ ``SystemExit``（文字列つき）．
    """
    if not ws.slides_parquet.exists():
        raise SystemExit(f"{ws.slides_parquet} がない．先に manifest を実行する（終了コード 2）") from None
    manifest = pd.read_parquet(ws.slides_parquet)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in manifest.columns]
    if missing_cols:
        raise SystemExit(f"{ws.slides_parquet} に列がない: {missing_cols}．manifest を作り直す")
    if not (ws.plan / "caps.json").exists():
        raise SystemExit(f"{ws.plan / 'caps.json'} がない．先に plan を実行する")
    slides = manifest[manifest["included"].astype(bool)].copy()
    has_plan = pd.Series([plan.selected_path(ws, sid).exists() for sid in slides["slide_id"]], index=slides.index)
    no_plan: list[str] = []
    table_base = manifest
    if args.pilot is not None:
        slides = slides[(slides["source"] == "idc") & has_plan]
        if args.pilot < 1:
            raise SystemExit("--pilot は 1 以上")
        if len(slides) == 0:
            raise SystemExit("試運転に使えるスライドがない（plan の選択がある IDC のスライドが 0 枚）")
        salt = ws.cfg.at("batching.salt") + "|pilot"
        chosen = select_pilot(slides, min(args.pilot, len(slides)), salt)
        slides = slides[slides["slide_id"].isin(chosen)]
        table_base = slides
    else:
        n_missing = int((~has_plan).sum())
        if n_missing:
            if not args.allow_missing_plan:
                raise SystemExit(f"plan の選択（selected）がない対象のスライドが {n_missing} 枚ある．plan を最後まで実行する（--allow-missing-plan で除外して進める）")
            _log.warning("plan の選択がないスライド %d 枚を除外する（no_plan）", n_missing)
            no_plan = sorted(slides.loc[~has_plan, "slide_id"])
            slides = slides[has_plan]
    instances = pd.read_parquet(ws.idc_instances_parquet) if ws.idc_instances_parquet.exists() else pd.DataFrame()
    if len(instances):
        instances = instances[instances["slide_id"].isin(set(slides["slide_id"])) & instances["download"].astype(bool)]
    idc_ids = set(slides.loc[slides["source"] == "idc", "slide_id"])
    no_instances = idc_ids - set(instances["slide_id"] if len(instances) else [])
    if no_instances:
        raise SystemExit(f"取得するインスタンスの一覧（{ws.idc_instances_parquet.name}）にないスライドが {len(no_instances)} 枚ある．manifest を作り直す")
    return slides.sort_values("slide_id", kind="stable").reset_index(drop=True), instances.reset_index(drop=True), table_base.reset_index(drop=True), no_plan


def retry_command(args: argparse.Namespace) -> str:
    """取り直しのコマンド行（この実行と同じ作業ディレクトリ・設定で ``--retry-failed``）．"""
    parts = [*program_name().split(), "run"]
    for flag, value in (("--work-dir", getattr(args, "work_dir", None)), ("--masks-dir", getattr(args, "masks_dir", None))):
        if value:
            parts += [flag, str(value)]
    for config in getattr(args, "config", None) or []:
        parts += ["--config", str(config)]
    if getattr(args, "pilot", None) is not None:
        parts += ["--pilot", str(args.pilot)]
    parts.append("--retry-failed")
    return " ".join(shlex.quote(p) for p in parts)


def main(args: argparse.Namespace) -> int:
    """run を実行し，終了コードを返す．止まった理由は必ず ``logs/run.log`` にも残す（想定外の例外は 1，前提・設定の食い違いは 2，中断は 130）．"""
    ws = make_workspace(args)
    layout = RunLayout.from_workspace(ws, pilot=args.pilot is not None)
    setup_logging(None if args.dry_run else layout.logs / "run.log", verbose=args.verbose)  # 計画の表示だけなら何も書かない
    try:
        with interrupt_on_signals():
            return _run(ws, layout, args)
    except KeyboardInterrupt as e:
        _log.error("中断した（%s）．再実行すると続きから進む", str(e) or "SIGINT")
        return 130
    except SystemExit as e:
        if isinstance(e.code, str):  # 前提が足りない，設定・計画の食い違い，別の run が動いている，など
            _log.error("%s", e.code)
            return 2
        raise
    except Exception as e:  # noqa: BLE001
        _log.error("run が失敗して止まった: %s: %s", type(e).__name__, e, exc_info=not already_logged(e))
        return 1


def _run(ws, layout: RunLayout, args: argparse.Namespace) -> int:
    try:
        settings = RunSettings.from_config(ws.cfg)
    except ValueError as e:
        raise SystemExit(f"設定が正しくない: {e}") from None
    opts = RunOptions(
        pilot=args.pilot, workers=args.workers, streams=args.streams, max_batches=args.max_batches, dry_run=args.dry_run,
        allow_missing_plan=args.allow_missing_plan, retry_failed=args.retry_failed or bool(args.retry_reason),
        retry_reasons=tuple(args.retry_reason or ()), allow_recipe_change=bool(getattr(args, "allow_recipe_change", False)),
        retry_hint=retry_command(args),
    )
    slides, instances, table_base, no_plan = load_inputs(ws, layout, args)
    return run_pipeline(ws, layout, slides, instances, table_base, no_plan, settings, opts)
