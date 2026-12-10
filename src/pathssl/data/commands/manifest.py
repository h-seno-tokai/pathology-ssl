"""manifest サブコマンド．引数を読んで ``pathssl.data.slides.manifest`` でスライド一覧を作る（``--refresh-masks`` ならマスクの照合だけ更新する）．"""

from __future__ import annotations

import argparse

from pathssl.data.commands.common import add_common_arguments, make_workspace
from pathssl.data.core.log import setup_logging
from pathssl.data.slides.manifest import build_manifest, normalize_projects, refresh_masks


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser, masks_dir=True)
    parser.add_argument("--projects", nargs="+", metavar="PROJECT", help="対象を絞る（例 TCGA-BRCA LUAD．空白かカンマ区切り）．省略時は全プロジェクト")
    parser.add_argument("--refresh-gdc", action="store_true", help="GDC の一覧を取り直す（既定はキャッシュを使う）")
    parser.add_argument(
        "--refresh-masks",
        action="store_true",
        help="既存の slides.parquet のマスクの検査と除外理由だけを更新する（通信なし．マスクの展開が進んだ後に使う）",
    )


def main(args: argparse.Namespace) -> int:
    ws = make_workspace(args)
    setup_logging(ws.logs / "manifest.log", verbose=args.verbose)
    projects = normalize_projects(args.projects, str(ws.cfg.at("gdc.program")))
    if args.refresh_masks:
        refresh_masks(ws)
    else:
        build_manifest(ws, projects=projects, refresh_gdc=args.refresh_gdc)
    return 0
