"""masks サブコマンド．引数を読んで ``pathssl.data.slides.mask_sync`` で GrandQC のマスクを取得・展開し，索引とマスクの照合を更新する．"""

from __future__ import annotations

import argparse

from pathssl.data.commands.common import add_common_arguments, make_workspace
from pathssl.data.core.log import get_logger, setup_logging
from pathssl.data.masks import archive
from pathssl.data.slides.mask_sync import run_masks

_log = get_logger("masks")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser, masks_dir=True)
    parser.add_argument("--only", nargs="+", metavar="TAR", help="対象の tar を絞る（例 BRCA LUAD_2．.tar は省略可，カンマ区切り可）")
    parser.add_argument("--no-download", action="store_true", help="取得しない（手元にある tar の検証・展開と索引だけ行う）")
    parser.add_argument("--no-extract", action="store_true", help="展開しない")
    parser.add_argument("--verify", action="store_true", help="展開済みの tar も，tar が手元にあれば md5 と展開されたファイルを確かめ直す")
    parser.add_argument("--no-refresh", action="store_true", help="slides.parquet のマスクの照合を更新しない")
    parser.add_argument("--refresh-record", action="store_true", help="Zenodo のレコードの一覧を取り直す")
    parser.add_argument("--connections", type=int, help="取得の並列数（省略時は設定の masks.download.connections）")


def main(args: argparse.Namespace) -> int:
    ws = make_workspace(args)
    setup_logging(ws.logs / "masks.log", verbose=args.verbose)
    try:
        result = run_masks(
            ws,
            only=args.only,
            download=not args.no_download,
            extract=not args.no_extract,
            verify=args.verify,
            refresh=not args.no_refresh,
            refresh_record=args.refresh_record,
            connections=args.connections,
        )
    except archive.LockedError as e:
        _log.error("%s", e)
        return 3
    print(result.summary)
    for p in result.problems:
        _log.warning("未完了: %s", p)
    return 0 if result.ok else 1
