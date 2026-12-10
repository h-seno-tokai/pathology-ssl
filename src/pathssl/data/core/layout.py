"""run / report / publish / gdc-download が共有する，出力先のパスの決まりと状態マーカー．

``RunLayout`` の ``root`` は，通常の実行なら作業ディレクトリ，試運転（``--pilot``）なら ``<作業ディレクトリ>/pilot``．
``root`` の下は同じ構成:

    raw/b<バッチ>/<slide_id>/        取得した生データ（バッチの後始末で消す）
    work/tiles/b<バッチ>/<slide_id>/ スライドごとの一時出力（<magcode>.tar と tiles.parquet．シャードの検証後に消す）
    state/                           マーカー（slides/，dl/，batch/，batches.json，run.lock，workers.lock）
    qc/<slide_id>.{jpg,png}          スライドのサムネイルと，同じ格子のマスクの値（報告の重ね合わせに使う）
    shards/<split>/<magcode>/        シャード
    tiles/<split>/<magcode>/         タイルの Parquet
    logs/，reports/<名前>/，slides.parquet

GDC から取った SVS（``gdc-download``）は，試運転でも共通の ``<作業ディレクトリ>/gdc/<slide_id>/<file_name>``．
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pathssl.data.core.config import Workspace
from pathssl.data.core.files import atomic_write_json

SPLITS = ("pretrain", "holdout")
STAGES = ("downloaded", "tiled", "sharded", "done")


def batch_name(batch: int) -> str:
    return f"b{int(batch):03d}"


def shard_name(split: str, magcode: str, batch: int, index: int) -> str:
    return f"{split}-{magcode}-{batch_name(batch)}-{int(index):04d}.tar"


@dataclass(frozen=True)
class RunLayout:
    base: Path  # 作業ディレクトリ
    root: Path  # 出力の根（通常は base，試運転は base/pilot）
    pilot: bool = False

    @classmethod
    def from_workspace(cls, ws: Workspace, *, pilot: bool = False) -> RunLayout:
        return cls(base=ws.root, root=ws.pilot if pilot else ws.root, pilot=pilot)

    # --- ディレクトリ
    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def work(self) -> Path:
        """パイプラインの一時出力（タイル化のスライドごとの出力）．``tmp`` のような一般的な名前は，ほかの作業の一時置き場と混ざるので避ける．"""
        return self.root / "work"

    @property
    def state(self) -> Path:
        return self.root / "state"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def shards(self) -> Path:
        return self.root / "shards"

    @property
    def tiles(self) -> Path:
        return self.root / "tiles"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def qc(self) -> Path:
        return self.root / "qc"

    @property
    def gdc(self) -> Path:
        return self.base / "gdc"

    @property
    def slides_parquet(self) -> Path:
        return self.root / "slides.parquet"

    @property
    def batch_plan(self) -> Path:
        return self.state / "batches.json"

    @property
    def lock_file(self) -> Path:
        return self.state / "run.lock"

    @property
    def workers_lock(self) -> Path:
        """タイル化のワーカーが共有ロックを持つファイル（再起動した run が，前回のワーカーの終わりを待つのに使う）．"""
        return self.state / "workers.lock"

    # --- バッチ・スライド
    def raw_batch(self, batch: int) -> Path:
        return self.raw / batch_name(batch)

    def raw_slide(self, batch: int, slide_id: str) -> Path:
        return self.raw_batch(batch) / slide_id

    def gdc_slide(self, slide_id: str, file_name: str) -> Path:
        return self.gdc / slide_id / file_name

    def work_batch(self, batch: int) -> Path:
        return self.work / "tiles" / batch_name(batch)

    def work_slide(self, batch: int, slide_id: str) -> Path:
        return self.work_batch(batch) / slide_id

    def slide_state(self, slide_id: str) -> Path:
        return self.state / "slides" / f"{slide_id}.json"

    def download_state(self, slide_id: str) -> Path:
        return self.state / "dl" / f"{slide_id}.json"

    def batch_mark(self, batch: int, stage: str) -> Path:
        return self.state / "batch" / f"{batch_name(batch)}.{stage}.json"

    def qc_thumb(self, slide_id: str) -> Path:
        return self.qc / f"{slide_id}.jpg"

    def qc_classes(self, slide_id: str) -> Path:
        return self.qc / f"{slide_id}.png"

    def misaligned_dir(self) -> Path:
        return self.reports / "misaligned"

    # --- シャード・タイル
    def shard_dir(self, split: str, magcode: str) -> Path:
        return self.shards / split / magcode

    def tiles_path(self, split: str, magcode: str, batch: int) -> Path:
        return self.tiles / split / magcode / f"{batch_name(batch)}.parquet"


# --------------------------------------------------------------------------- マーカー


def read_json(path: str | os.PathLike) -> dict[str, Any] | None:
    """マーカーを読む．なければ，壊れていても None（壊れたものは無いものとして作り直す）．"""
    try:
        with open(path, encoding="utf-8") as fh:
            obj = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def write_mark(path: str | os.PathLike, obj: dict[str, Any]) -> None:
    atomic_write_json(path, obj, indent=None)
