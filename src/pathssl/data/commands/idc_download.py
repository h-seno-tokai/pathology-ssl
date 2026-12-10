"""idc-download サブコマンド．スライドの DICOM（IDC の VOLUME のインスタンス）を GCS から取る．

``--slides FILE`` のスライド（バーコードか slide_id．書き方は gdc-download の ``--slides`` と同じ）について，``meta/idc_instances.parquet`` の
``download`` が真のインスタンス（ピラミッドの各レベル．サムネイルなどは取らない）を ``<置き場>/<slide_id>/<instance_uuid>.dcm`` に取る
（スライドごとのこのディレクトリを OpenSlide で開ける）．取得は ``run`` と同じ ``BatchDownloader``（``idc.streams`` 本のストリーム）で，
1 ファイルずつ大きさと応答の ``x-goog-hash`` の md5 を確かめてから置き換える（検証の前は ``.part``）．
スライドの全ファイルが揃ったら ``<置き場>/<slide_id>/DONE.json`` を書く．済んでいるファイルは取り直さない．
取得に失敗したスライドのうち取り直せば直るかもしれないもの（通信の失敗など）は，``download.pass_wait_s`` だけ待って ``download.slide_passes`` 回まで取り直す．
失敗が残れば終了コード 1，前提の不足（slides.parquet・idc_instances.parquet がない，一覧のスライドが表にない）は 2．
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pathssl.data.commands.common import add_common_arguments, make_workspace
from pathssl.data.core.log import setup_logging
from pathssl.data.slides.listing import read_slide_list, select_listed_slides
from pathssl.data.sources.idc_download import run_idc_download, slide_fetches


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser)
    parser.add_argument("--slides", type=Path, required=True, metavar="FILE",
                        help="取るスライドの一覧（バーコードか slide_id．1 行に 1 つ，または見出しつきの CSV）")
    parser.add_argument("--dest", type=Path, required=True, metavar="DIR", help="置き場（<DIR>/<slide_id>/<instance_uuid>.dcm）")
    parser.add_argument("--streams", type=int, help="並列のストリーム数（既定は設定の idc.streams）")
    parser.add_argument("--limit", type=int, help="先頭からこの枚数だけ（動作確認用）")
    parser.add_argument("--log", type=Path, metavar="FILE", help="ログの出力先（既定は <work-dir>/logs/idc-download.log）．進捗の JSON は同じ場所の <名前>-progress.json")


def main(args: argparse.Namespace) -> int:
    ws = make_workspace(args)
    log_file = Path(args.log) if getattr(args, "log", None) else ws.logs / "idc-download.log"
    setup_logging(log_file, verbose=args.verbose)
    for need, hint in ((ws.slides_parquet, "manifest"), (ws.idc_instances_parquet, "manifest")):
        if not need.exists():
            raise SystemExit(f"{need} がない．先に {hint} を実行する")
    cfg = ws.cfg
    dest_root = Path(args.dest).expanduser().resolve()
    slides = pd.read_parquet(ws.slides_parquet)
    tokens = read_slide_list(args.slides)
    if not tokens:
        raise SystemExit(f"{args.slides} に取るスライドがない")
    todo = select_listed_slides(slides, tokens)
    if args.limit:
        todo = todo.head(args.limit)
    ids = list(todo["slide_id"])
    inst = pd.read_parquet(ws.idc_instances_parquet)
    inst = inst[inst["download"].astype(bool) & inst["slide_id"].isin(ids)]
    fetches = slide_fetches(dest_root, inst)
    barcode = dict(zip(todo["slide_id"], todo["slide_barcode"], strict=True))

    streams = int(args.streams or cfg.at("idc.streams"))
    return run_idc_download(
        cfg=cfg, dest_root=dest_root, log_file=log_file, ids=ids, fetches=fetches, barcode=barcode, streams=streams,
    )
