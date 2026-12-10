"""gdc-download サブコマンド．スライドの SVS を GDC から取る．

既定の対象は，``meta/slides.parquet`` の対象（``included``）のうち取得元が ``gdc`` のもの（IDC にないスライド）．マスクがないなどで除外されたスライドは取らない
（通常は対象が 0 枚で，何もしない）．``--slides FILE`` を渡すと，``included`` や ``source``，処理の印にかかわらず，FILE に書いたスライド
（バーコードか slide_id）を FILE の順に取る．``--dest DIR`` で置き場を変えられる（既定は ``<作業ディレクトリ>/gdc``）．
1 ファイルを Range 要求で区切って ``gdc.download.connections``（``--connections``）本の接続で取り，組み上げたファイルの md5 を GDC の ``md5sum`` と照合してから
``<置き場>/<slide_id>/<file_name>`` に置く（検証の前は ``.part``）．済んだスライドには ``<置き場>/<slide_id>/DONE.json`` を書く．
``--parallel-files N`` は N 個のファイルを同時に取る（接続の総数は変えず，1 ファイルあたり ``connections // N`` 本．ファイルの終わりで接続が遊ぶのを減らす）．
失敗したスライドは書きかけを残さず，次のスライドへ進む．``--passes`` が 2 以上なら，``--pass-wait`` 秒待って失敗したものだけを取り直す．
最後に失敗が残れば終了コード 1 を返す．何度実行してもよく，済んでいるものは取り直さない．
``run`` は，既定の対象が揃ったら最後のバッチで処理する（処理が済むとファイルは消える）．
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pathssl.data.commands.common import add_common_arguments, make_workspace
from pathssl.data.core.layout import RunLayout
from pathssl.data.core.log import get_logger, setup_logging
from pathssl.data.slides.listing import pending_gdc_slides, read_slide_list, select_listed_slides
from pathssl.data.sources.gdc_download import run_gdc_download

_log = get_logger("gdc-download")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser)
    parser.add_argument("--connections", type=int, help="並列の接続の総数（既定は設定の gdc.download.connections）")
    parser.add_argument("--slide-id", nargs="+", metavar="ID", help="これらのスライドだけ取る")
    parser.add_argument("--limit", type=int, help="先頭からこの枚数だけ（動作確認用）")
    parser.add_argument("--slides", type=Path, metavar="FILE", help="取るスライドの一覧（バーコードか slide_id．1 行に 1 つ，または見出しつきの CSV）．"
                        "included・source・処理の印にかかわらず，この順に取る")
    parser.add_argument("--dest", type=Path, metavar="DIR", help="置き場（<DIR>/<slide_id>/<file_name>．既定は <work-dir>/gdc）")
    parser.add_argument("--parallel-files", type=int, default=1, metavar="N",
                        help="同時に取るファイルの数（接続の総数は変えず，1 ファイルあたり connections // N 本）")
    parser.add_argument("--passes", type=int, default=1, metavar="N", help="失敗したスライドを取り直すまでの試行の回数（最初の試行を含む）")
    parser.add_argument("--pass-wait", type=float, default=300.0, metavar="SEC", help="取り直しの前に待つ秒数")
    parser.add_argument("--log", type=Path, metavar="FILE", help="ログの出力先（既定は <work-dir>/logs/gdc-download.log）．進捗の JSON は同じ場所の <名前>-progress.json")


def main(args: argparse.Namespace) -> int:
    ws = make_workspace(args)
    log_file = Path(args.log) if getattr(args, "log", None) else ws.logs / "gdc-download.log"
    setup_logging(log_file, verbose=args.verbose)
    if not ws.slides_parquet.exists():
        raise SystemExit(f"{ws.slides_parquet} がない．先に manifest を実行する")
    cfg = ws.cfg
    dcfg = cfg.at("gdc.download")
    layout = RunLayout.from_workspace(ws)
    dest_root = Path(args.dest).expanduser().resolve() if getattr(args, "dest", None) else layout.gdc
    slides = pd.read_parquet(ws.slides_parquet)
    list_file = getattr(args, "slides", None)
    if list_file:
        tokens = read_slide_list(list_file)
        if not tokens:
            raise SystemExit(f"{list_file} に取るスライドがない")
        todo = select_listed_slides(slides, tokens)
        if args.slide_id:
            todo = todo[todo["slide_id"].isin(args.slide_id)].reset_index(drop=True)
    else:
        todo = pending_gdc_slides(layout, slides, only=args.slide_id)
    if args.limit:
        todo = todo.head(args.limit)
    if not len(todo):
        _log.info("GDC から取るスライドはない")
        return 0
    connections = int(args.connections or dcfg["connections"])
    parallel = max(1, min(int(getattr(args, "parallel_files", 1) or 1), len(todo)))
    per_file = max(1, connections // parallel)
    passes = max(1, int(getattr(args, "passes", 1) or 1))
    pass_wait = float(getattr(args, "pass_wait", 300.0))
    write_markers = bool(list_file or getattr(args, "dest", None))  # 既定の取得（run が使う gdc/）には印を置かない
    return run_gdc_download(
        todo, cfg=cfg, dest_root=dest_root, log_file=log_file, parallel=parallel, per_file=per_file, passes=passes, pass_wait=pass_wait,
        write_markers=write_markers,
    )
