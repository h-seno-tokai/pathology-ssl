"""plan サブコマンド．引数を読んで ``pathssl.data.tiles.plan`` で候補タイルの数え上げ・割り当て・選択を行う．"""

from __future__ import annotations

import argparse
from pathlib import Path

from pathssl.data.commands.common import add_common_arguments, make_workspace
from pathssl.data.core.log import setup_logging
from pathssl.data.tiles.plan import run_plan


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser, masks_dir=True)
    parser.add_argument("--slides", type=Path, help="スライド表（既定は <work-dir>/meta/slides.parquet）")
    parser.add_argument("--projects", nargs="+", metavar="PROJECT", help="対象を絞る（例 TCGA-BRCA LUAD．空白かカンマ区切り）．絞ると上限も絞った集合で決まる")
    parser.add_argument("--limit", type=int, help="先頭からこの枚数だけ（動作確認用）")
    parser.add_argument("--workers", type=int, help="プロセス数（既定は設定の plan.workers．1 なら同じプロセスで順に）")
    parser.add_argument("--rescan", action="store_true", help="数え上げ済みでも読み直す")
    parser.add_argument("--no-scan", action="store_true", help="数え上げは飛ばし，済んだ結果から割り当てと選択だけをやり直す")
    parser.add_argument("--allow-failures", action="store_true", help="数え上げに失敗したスライドがあっても，それを候補 0 として進める")
    parser.add_argument("--force", action="store_true", help="既にある計画（caps.json）が別のスライドの集合のものでも上書きする")


def main(args: argparse.Namespace) -> int:
    from pathssl.data.slides.manifest import normalize_projects

    ws = make_workspace(args)
    setup_logging(ws.logs / "plan.log", verbose=args.verbose)
    projects = normalize_projects(args.projects, str(ws.cfg.at("gdc.program")))
    result = run_plan(
        ws,
        slides_path=args.slides,
        projects=projects,
        limit=args.limit,
        workers=args.workers,
        rescan=args.rescan,
        scan=not args.no_scan,
        allow_failures=args.allow_failures,
        force=args.force,
    )
    if result.failures and not args.allow_failures:
        return 1
    return 0
