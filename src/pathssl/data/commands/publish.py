"""publish サブコマンド．引数を読んで ``pathssl.data.reporting.publish`` で小さなメタデータを公開用のディレクトリにコピーする．"""

from __future__ import annotations

import argparse

from pathssl.data.commands.common import add_common_arguments, make_workspace
from pathssl.data.core.layout import RunLayout
from pathssl.data.core.log import setup_logging
from pathssl.data.reporting.publish import DEFAULT_MAX_BYTES, run_publish


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser, publish_dir=True)
    parser.add_argument("--pilot", action="store_true", help="試運転（<work-dir>/pilot）の出力を公開する")
    parser.add_argument("--report", nargs="+", metavar="NAME", help="コピーする報告の名前（既定は reports/ の下のすべて）")
    parser.add_argument("--max-file-mb", type=float, default=DEFAULT_MAX_BYTES / 1e6, help="これより大きいファイルは飛ばす（MB．既定 200）")
    parser.add_argument("--dry-run", action="store_true", help="コピーする一覧を表示するだけ")


def main(args: argparse.Namespace) -> int:
    ws = make_workspace(args)
    layout = RunLayout.from_workspace(ws, pilot=args.pilot)
    setup_logging(layout.logs / "publish.log", verbose=args.verbose)
    return run_publish(ws, layout, report_names=args.report, max_file_mb=args.max_file_mb, dry_run=args.dry_run)
