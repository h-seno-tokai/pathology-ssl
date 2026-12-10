"""run の設定: 設定ファイルから読む ``RunSettings``・``RunOptions``，位置合わせの設定の検査，タイル化・位置合わせの設定（recipe）の比較．"""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import Any

from pathssl.data.tiles import render
from pathssl.data.tiles.align import AlignParams


def _number(cfg, key: str, default: float) -> float:
    """設定の数値（キーがなければ ``default``）．null や数でない値は ``ValueError``（``null`` が有効な項目と取り違えやすいので，原因が分かる文にする）．"""
    try:
        return float(cfg.at(key, default))
    except (TypeError, ValueError):
        raise ValueError(f"{key} は数値（null にはできない）: {cfg.at(key, default)!r}") from None


def align_params_from_config(cfg) -> AlignParams:
    """設定（``tiling.mask_iou_min``・``tiling.mask_precision_min``・``tiling.align.*``・``masks.geometry``）から位置合わせの設定を作って検査する．

    ``run`` と ``report`` が同じ読み方・同じ検査をする．正しくなければ ``ValueError``（``null`` が有効な項目と取り違えやすいので，原因が分かる文にする）．
    """
    align = AlignParams(
        iou_min=float(cfg.at("tiling.mask_iou_min", 0.5)),
        min_side=int(cfg.at("tiling.align.min_side", 1000)),
        max_side=int(cfg.at("tiling.align.max_side", 4096)),
        thumb_side=int(cfg.at("tiling.align.thumb_side", 800)),
        geometry=str(cfg.at("masks.geometry", "patch_grid")),
        max_bg_spread=int(cfg.at("tiling.align.max_bg_spread", 80)),
        variants=tuple(str(v) for v in cfg.at("tiling.align.variants", ("sat", "hue", "loose"))),
        pen_free=bool(cfg.at("tiling.align.pen_free", True)),
        precision_min=(None if cfg.at("tiling.mask_precision_min", None) is None else float(cfg.at("tiling.mask_precision_min"))),
        recall_min=(None if cfg.at("tiling.align.recall_min", None) is None else float(cfg.at("tiling.align.recall_min"))),
        recall_precision_floor=_number(cfg, "tiling.align.recall_precision_floor", AlignParams.recall_precision_floor),
        recall_max_mask_frac=_number(cfg, "tiling.align.recall_max_mask_frac", AlignParams.recall_max_mask_frac),
    )
    if not align.variants or not set(align.variants) <= {"sat", "hue", "loose"}:
        raise ValueError("tiling.align.variants は sat・hue・loose から 1 つ以上")
    if not 0.0 <= align.iou_min <= 1.0:
        raise ValueError("tiling.mask_iou_min は 0 から 1")
    if align.precision_min is not None and not 0.0 < align.precision_min <= 1.0:
        raise ValueError("tiling.mask_precision_min は null か 0 より大きく 1 以下")
    if align.recall_min is not None and not 0.0 < align.recall_min <= 1.0:
        raise ValueError("tiling.align.recall_min は null か 0 より大きく 1 以下")
    if not 0.0 <= align.recall_precision_floor <= 1.0:
        raise ValueError("tiling.align.recall_precision_floor は 0 から 1")
    if not 0.0 < align.recall_max_mask_frac <= 1.0:
        raise ValueError("tiling.align.recall_max_mask_frac は 0 より大きく 1 以下")
    return align


@dataclass(frozen=True)
class RunSettings:
    tile: render.TileParams
    align: AlignParams
    codes: tuple[tuple[str, float], ...]
    batch_salt: str
    batch_bytes: int
    max_raw_batches: int
    min_free_bytes: int
    shard_target_bytes: int
    shuffle_salt: str
    workers: int
    streams: int
    pool_retries: int
    job_timeout_s: float | None
    dl_tries: int
    dl_slide_passes: int
    dl_pass_waits: tuple[float, ...]
    dl_max_failed_frac: float
    dl_timeout: float
    dl_chunk: int
    guard_poll_s: float
    fstrim_cmd: str
    fstrim_argv: tuple[str, ...]
    fstrim_timeout_s: float
    milestones: tuple[int, ...]

    @classmethod
    def from_config(cls, cfg) -> RunSettings:
        tile = render.TileParams(
            size=int(cfg.at("tiles.size")),
            quality=int(cfg.at("tiles.jpeg_quality")),
            subsampling=str(cfg.at("tiles.subsampling")),
            level_slack=float(cfg.at("tiles.level_slack", 1.0)),
            max_failed_frac=float(cfg.at("tiling.max_failed_tile_frac", 0.02)),
        )
        align = align_params_from_config(cfg)
        if tile.level_slack < 1.0:
            raise ValueError("tiles.level_slack は 1.0 以上")
        fstrim_cmd = str(cfg.at("download.fstrim_cmd", "") or "")
        try:
            fstrim_argv = tuple(shlex.split(fstrim_cmd))  # 開始時に 1 度だけ解釈する（後片付けの最中に失敗しない）
        except ValueError as e:
            raise ValueError(f"download.fstrim_cmd を解釈できない（{e}）: {fstrim_cmd!r}") from None
        if int(cfg.at("download.slide_passes", 3)) < 0:
            raise ValueError("download.slide_passes は 0 以上")
        if not 0.0 <= float(cfg.at("download.max_failed_frac", 0.05)) <= 1.0:
            raise ValueError("download.max_failed_frac は 0 から 1")
        return cls(
            tile=tile,
            align=align,
            codes=tuple((c, float(t)) for c, t in cfg.targets),
            batch_salt=str(cfg.at("batching.salt")),
            batch_bytes=int(cfg.at("batching.batch_bytes")),
            max_raw_batches=int(cfg.at("batching.max_raw_batches")),
            min_free_bytes=int(cfg.at("batching.min_free_bytes")),
            shard_target_bytes=int(cfg.at("shards.target_bytes")),
            shuffle_salt=str(cfg.at("shards.shuffle_salt")),
            workers=int(cfg.at("tiling.workers")),
            streams=int(cfg.at("idc.streams")),
            pool_retries=int(cfg.at("tiling.pool_retries", 2)),
            job_timeout_s=(float(cfg.at("tiling.job_timeout_s", 3600) or 0) or None),
            dl_tries=int(cfg.at("download.tries", 6)),
            dl_slide_passes=int(cfg.at("download.slide_passes", 3)),
            dl_pass_waits=tuple(float(x) for x in (cfg.at("download.pass_wait_s", (300, 900, 2700)) or (0,))),
            dl_max_failed_frac=float(cfg.at("download.max_failed_frac", 0.05)),
            dl_timeout=float(cfg.at("download.timeout_s", 60)),
            dl_chunk=int(cfg.at("download.chunk_bytes", 4 << 20)),
            guard_poll_s=float(cfg.at("download.guard_poll_s", 15)),
            fstrim_cmd=fstrim_cmd,
            fstrim_argv=fstrim_argv,
            fstrim_timeout_s=float(cfg.at("download.fstrim_timeout_s", 3600)),
            milestones=tuple(int(m) for m in cfg.at("progress.milestones", (25, 50, 75, 100))),
        )

    def recipe(self) -> dict[str, Any]:
        """出力の中身を決める設定（タイル化・位置合わせ）．再開のときに，途中から変わっていないことを確かめる．"""
        return render.recipe_of(self.tile, self.align)


# recipe の項目 → それを決める設定のキー（食い違いを知らせるときに添える）
RECIPE_KEYS = {
    "tile.size": "tiles.size",
    "tile.quality": "tiles.jpeg_quality",
    "tile.subsampling": "tiles.subsampling",
    "tile.level_slack": "tiles.level_slack",
    "tile.max_failed_frac": "tiling.max_failed_tile_frac",
    "align.iou_min": "tiling.mask_iou_min",
    "align.min_side": "tiling.align.min_side",
    "align.max_side": "tiling.align.max_side",
    "align.thumb_side": "tiling.align.thumb_side",
    "align.geometry": "masks.geometry",
    "align.max_bg_spread": "tiling.align.max_bg_spread",
    "align.precision_min": "tiling.mask_precision_min",
    "align.recall_min": "tiling.align.recall_min",
    "align.recall_precision_floor": "tiling.align.recall_precision_floor",
    "align.recall_max_mask_frac": "tiling.align.recall_max_mask_frac",
}


def tool_versions() -> dict[str, str]:
    """出力に効くライブラリの版（OpenSlide の本体とバインディング，Pillow）．"""
    out: dict[str, str] = {}
    try:
        import openslide

        out["openslide"] = str(openslide.__library_version__)
        out["openslide_python"] = str(openslide.__version__)
    except Exception:  # noqa: BLE001
        out["openslide"] = out["openslide_python"] = "unknown"
    import PIL

    out["pillow"] = str(PIL.__version__)
    return out


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def recipe_changes(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """2 つの recipe で値の違う項目（``tile.quality（tiles.jpeg_quality）: 90 → 85`` の形）．"""
    a, b = _flatten(old), _flatten(new)
    missing = object()
    out = []
    for key in sorted(set(a) | set(b)):
        if a.get(key, missing) != b.get(key, missing):
            out.append(f"{key}（{RECIPE_KEYS.get(key, key)}）: {a.get(key, '-')} → {b.get(key, '-')}")
    return out


@dataclass(frozen=True)
class RunOptions:
    pilot: int | None = None
    workers: int | None = None
    streams: int | None = None
    max_batches: int | None = None
    dry_run: bool = False
    allow_missing_plan: bool = False
    retry_failed: bool = False
    retry_reasons: tuple[str, ...] = ()
    allow_recipe_change: bool = False
    retry_hint: str = ""  # 取り直しのコマンド行（run.py が作る．警告に添える）
