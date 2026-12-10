"""サブコマンド共通の引数と，引数から ``Workspace`` を作る処理，使い方の表示に使う起動した名前．"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pathssl.data.core.config import DEFAULT_CONFIG, Workspace, load_config

COMMAND = "pathssl-data"
MODULE_COMMAND = "python -m pathssl.data"


def program_name() -> str:
    """起動した名前．``pathssl-data`` コマンドで起動したなら ``pathssl-data``，それ以外は ``python -m pathssl.data``．"""
    return COMMAND if Path(sys.argv[0] if sys.argv else "").name == COMMAND else MODULE_COMMAND


def add_common_arguments(parser: argparse.ArgumentParser, *, masks_dir: bool = False, publish_dir: bool = False) -> None:
    """``--work-dir`` ``--config`` ``-v`` と，必要なら ``--masks-dir`` ``--publish-dir`` を足す．"""
    parser.add_argument("--work-dir", type=Path, help="作業ディレクトリ（省略時はローカル設定の paths.work_dir）")
    parser.add_argument(
        "--config",
        type=Path,
        action="append",
        metavar="YAML",
        help=f"レシピの YAML（複数可，後のものが優先）．省略時は {DEFAULT_CONFIG.name}．同じ場所の *.local.yaml は自動で重ねる",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="DEBUG ログも出す")
    if masks_dir:
        parser.add_argument("--masks-dir", type=Path, help="GrandQC マスクの置き場（省略時は <work-dir>/grandqc_masks）")
    if publish_dir:
        parser.add_argument("--publish-dir", type=Path, help="公開用メタデータの出力先")


def make_workspace(args: argparse.Namespace) -> Workspace:
    """設定を読み，CLI 引数 > ローカル設定の ``paths`` > 既定 の順でパスを決める．"""
    cfg = load_config(args.config)
    paths = cfg.get("paths") or {}
    work_dir = getattr(args, "work_dir", None) or paths.get("work_dir")
    if not work_dir:
        raise SystemExit("作業ディレクトリが決まらない: --work-dir を渡すか，ローカル設定の paths.work_dir を書く")
    root = Path(work_dir).expanduser().resolve()
    masks = getattr(args, "masks_dir", None) or paths.get("masks_dir") or root / "grandqc_masks"
    publish = getattr(args, "publish_dir", None) or paths.get("publish_dir")
    return Workspace(
        root=root,
        cfg=cfg,
        masks_dir=Path(masks).expanduser().resolve(),
        publish_dir=Path(publish).expanduser().resolve() if publish else None,
    )
