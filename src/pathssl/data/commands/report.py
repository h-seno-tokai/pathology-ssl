"""report サブコマンド．引数を読んで ``pathssl.data.reporting.report`` で件数・失敗・QC 画像の報告を作り，標準出力に出す．"""

from __future__ import annotations

import argparse
import time

from pathssl.data.commands.common import add_common_arguments, make_workspace
from pathssl.data.core.layout import RunLayout
from pathssl.data.core.log import get_logger, setup_logging
from pathssl.data.core.progress import human_duration
from pathssl.data.reporting.report import build_report

_log = get_logger("report")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser, masks_dir=True)
    parser.add_argument("--pilot", action="store_true", help="試運転（<work-dir>/pilot）の出力を報告する")
    parser.add_argument("--name", default="latest", help="出力先 reports/<名前>/（既定は latest）")
    parser.add_argument("--workers", type=int, help="見積りに使うワーカー数（既定は設定の tiling.workers）")


def main(args: argparse.Namespace) -> int:
    ws = make_workspace(args)
    layout = RunLayout.from_workspace(ws, pilot=args.pilot)
    setup_logging(layout.logs / "report.log", verbose=args.verbose)
    if not layout.slides_parquet.exists() and not ws.slides_parquet.exists():
        _log.error("スライドの表がない（先に manifest と run を実行する）")
        return 2
    t0 = time.time()
    try:
        summary = build_report(ws, layout, args.name, workers=args.workers)
    except SystemExit as e:
        if isinstance(e.code, str):  # 設定が正しくない（run と同じ文）
            _log.error("%s", e.code)
            return 2
        raise
    out_dir = layout.reports / args.name
    print((out_dir / "report.md").read_text(encoding="utf-8"))
    _log.info("報告を書いた: %s（%s，画像 %d 枚）", out_dir, human_duration(time.time() - t0), len(summary["images"]))
    return 0
