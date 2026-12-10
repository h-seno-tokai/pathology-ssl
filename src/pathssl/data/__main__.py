"""``pathssl-data <サブコマンド>`` の入口（``python -m pathssl.data <サブコマンド>`` でも同じ）．

使い方の表示は，起動した名前（``pathssl-data`` か ``python -m pathssl.data``）で書く．
各サブコマンドは ``pathssl.data.commands`` の同名のモジュールにあり，``add_arguments(parser)`` で引数を足し，
``main(args) -> int`` で実行する．使うサブコマンドのモジュールだけを読み込む．
サブコマンドから漏れた例外はここで受け，ログに残して終了コード 1 を返す（文字列つきの ``SystemExit``，つまり前提の不足などは，
ログに残して 2）．どのサブコマンドも，止まった理由が標準エラーだけに出て消えることはない．
"""

from __future__ import annotations

import argparse
import importlib
import sys

from pathssl.data.commands.common import program_name
from pathssl.data.core.log import get_logger

# サブコマンド名 -> (モジュール, 説明)
SUBCOMMANDS: dict[str, tuple[str, str]] = {
    "manifest": ("pathssl.data.commands.manifest", "スライド一覧（GDC・SVS ヘッダ・IDC・マスク・分割）を作る"),
    "masks": ("pathssl.data.commands.masks", "GrandQC マスクを取得・検証・展開して索引を作る"),
    "plan": ("pathssl.data.commands.plan", "候補タイルの組織割合を数え，枚数の割り当てと選択を決める"),
    "run": ("pathssl.data.commands.run", "取得・タイル化・シャード書き出しを実行する"),
    "gdc-download": ("pathssl.data.commands.gdc_download", "IDC にないスライドの SVS を GDC から取得する"),
    "idc-download": ("pathssl.data.commands.idc_download", "一覧のスライドの DICOM を IDC から取得する"),
    "report": ("pathssl.data.commands.report", "件数・失敗・QC 画像の報告を作る"),
    "publish": ("pathssl.data.commands.publish", "小さなメタデータだけを公開用ディレクトリにコピーする"),
}


def _top_help() -> str:
    width = max(len(n) for n in SUBCOMMANDS)
    prog = program_name()
    lines = [f"usage: {prog} <サブコマンド> [引数]", "", "サブコマンド:"]
    lines += [f"  {name:<{width}}  {desc}" for name, (_, desc) in SUBCOMMANDS.items()]
    lines += ["", f"各サブコマンドの引数は {prog} <サブコマンド> --help"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(_top_help())
        return 0 if argv else 2
    name = argv[0]
    if name not in SUBCOMMANDS:
        print(f"不明なサブコマンド: {name}\n\n{_top_help()}", file=sys.stderr)
        return 2
    module_name, description = SUBCOMMANDS[name]
    module = importlib.import_module(module_name)
    parser = argparse.ArgumentParser(prog=f"{program_name()} {name}", description=description)
    module.add_arguments(parser)
    args = parser.parse_args(argv[1:])
    try:
        return int(module.main(args) or 0)
    except SystemExit as e:
        if isinstance(e.code, str):
            get_logger().error("%s", e.code)
            return 2
        raise
    except Exception:  # noqa: BLE001
        get_logger().exception("%s が想定外のエラーで止まった", name)
        return 1


if __name__ == "__main__":
    sys.exit(main())
