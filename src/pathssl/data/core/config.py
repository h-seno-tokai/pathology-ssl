"""レシピ設定（YAML）の読み込みと，作業ディレクトリのレイアウト．

設定は ``configs/data/tcga.yaml``（レシピ．実行環境に依存する値を含まない）を基本に，
同じ場所の ``tcga.local.yaml``（パスや TRIM コマンドなど）と ``--config`` で足した YAML を
後勝ちで深くマージする．
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "data" / "tcga.yaml"

_MISSING = object()


def magcode(target_mpp: float) -> str:
    """目標 MPP（µm/px）から倍率コードを作る．0.25 → ``m025``，0.5 → ``m050``，1.0 → ``m100``，2.0 → ``m200``．"""
    return f"m{round(target_mpp * 100):03d}"


def deep_merge(base: dict, override: dict) -> dict:
    """``override`` を ``base`` に深くマージした新しい辞書を返す（辞書は再帰的に，それ以外は置き換え）．"""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


class Config(dict):
    """入れ子の辞書．``cfg.at("tiles.size")`` のようにドット区切りで取れる．"""

    sources: list[Path]

    def at(self, dotted: str, default: Any = _MISSING) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            elif default is _MISSING:
                raise KeyError(f"設定 {dotted!r} がありません（{part!r} が見つからない）")
            else:
                return default
        return node

    @property
    def targets(self) -> list[tuple[str, float]]:
        """``[(倍率コード, 目標 MPP), ...]``（設定の順）．"""
        return [(magcode(t), float(t)) for t in self.at("tiles.targets")]


def load_config(paths: Iterable[str | Path] | None = None, *, auto_local: bool = True) -> Config:
    """YAML を順に読んで後勝ちでマージする．

    ``paths`` が空なら既定のレシピ．``auto_local`` が真のとき，最初のファイルと同じ場所の
    ``<名前>.local.yaml`` があれば，最初のファイルの直後（追加の ``--config`` より弱い上書き）にマージする．
    """
    files = [Path(p) for p in (paths or [])]
    if not files:
        files = [DEFAULT_CONFIG]
    missing = [f for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"設定ファイルがありません: {', '.join(map(str, missing))}（--config で指定する）")
    chain = [files[0]]
    if auto_local:
        local = files[0].with_name(files[0].stem + ".local.yaml")
        if local.is_file():
            chain.append(local)
    chain.extend(files[1:])
    merged: dict = {}
    for f in chain:
        with open(f, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{f}: 最上位は辞書でなければならない")
        merged = deep_merge(merged, data)
    cfg = Config(merged)
    cfg.sources = chain
    validate_config(cfg)
    return cfg


def validate_config(cfg: Config) -> None:
    """取り違えやすい項目だけ検査する（キーの有無，範囲）．"""
    size = cfg.at("tiles.size")
    if not isinstance(size, int) or size <= 0:
        raise ValueError("tiles.size は正の整数")
    targets = cfg.at("tiles.targets")
    if not targets or any(float(t) <= 0 for t in targets):
        raise ValueError("tiles.targets は正の数のリスト")
    codes = [magcode(t) for t in targets]
    if len(set(codes)) != len(codes):
        raise ValueError("tiles.targets の倍率コードが重複している")
    totals = cfg.at("allocation.totals")
    if set(totals) != set(codes):
        raise ValueError(f"allocation.totals のキー {sorted(totals)} が tiles.targets の倍率コード {sorted(codes)} と一致しない")
    for key in ("tiles.min_tissue_frac", "holdout.fraction"):
        v = float(cfg.at(key))
        if not 0 < v < 1:
            raise ValueError(f"{key} は 0 と 1 の間")
    if int(cfg.at("holdout.min_patients")) < 0:
        raise ValueError("holdout.min_patients は 0 以上")
    if float(cfg.at("tiles.upsample_tolerance")) < 1:
        raise ValueError("tiles.upsample_tolerance は 1 以上")
    if cfg.at("masks.geometry", "patch_grid") not in ("patch_grid", "nominal"):
        raise ValueError("masks.geometry は patch_grid か nominal")


@dataclass(frozen=True)
class Workspace:
    """作業ディレクトリのレイアウト．サブコマンドはここから各パスを取る．

    ``<root>/meta``（マニフェスト・計画・キャッシュ），``state``（スライド・バッチごとのマーカー），
    ``logs``，``raw``（取得中の生データ），``plan``（候補の数え上げ・割り当て・選択），``shards/<split>/<magcode>``，
    ``tiles/<split>/<magcode>``，``pilot``（試運転の出力，同じ構成），``reports/<名前>``，``work``（タイル化の一時出力）．
    """

    root: Path
    cfg: Config
    masks_dir: Path
    publish_dir: Path | None = None

    @property
    def meta(self) -> Path:
        return self.root / "meta"

    @property
    def state(self) -> Path:
        return self.root / "state"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def shards(self) -> Path:
        return self.root / "shards"

    @property
    def tiles(self) -> Path:
        return self.root / "tiles"

    @property
    def pilot(self) -> Path:
        return self.root / "pilot"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def work(self) -> Path:
        return self.root / "work"

    @property
    def plan(self) -> Path:
        """``plan`` サブコマンドの出力（``scan/``，``selected/<slide_id>.parquet``，``caps.json``，``summary.parquet``）．"""
        return self.root / "plan"

    @property
    def slides_parquet(self) -> Path:
        return self.meta / "slides.parquet"

    @property
    def idc_instances_parquet(self) -> Path:
        return self.meta / "idc_instances.parquet"
