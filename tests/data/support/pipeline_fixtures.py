"""パイプライン（run / report / publish）のテスト用の合成データ．

小さな SVS（ピンクの楕円の組織）を，IDC の DICOM の代わりに GCS 風のローカルサーバーから配り（OpenSlide は中身で形式を判定するので，
``.dcm`` の名前で置いた SVS を開ける），マスクの PNG とマニフェスト・インスタンス表を作る．``plan`` を実行すれば選択（selected）と上限（caps.json）もできる．
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from pathssl.data.core import config
from pathssl.data.core.config import Workspace
from pathssl.data.masks import geometry
from pathssl.data.tiles import plan
from tests.data.support.gcs_server import GcsLikeServer
from tests.data.support.tiff_builder import build_pyramid_svs, synth_tissue_image

BATCH2 = {"batching": {"batch_bytes": 4_500_000}}  # 1 スライド約 2.1 MB → 2 枚ずつ（6 枚で 3 バッチ）
WIDTH, HEIGHT, MPP, MASK_MPP = 4096, 3072, 0.5, 1.0
MASK_SIZE = (geometry.canvas_size(WIDTH, MPP, MASK_MPP), geometry.canvas_size(HEIGHT, MPP, MASK_MPP))  # (2048, 1536)


@functools.lru_cache(maxsize=4)
def svs_bytes(seed: int = 0) -> tuple[bytes, Image.Image]:
    return build_pyramid_svs(WIDTH, HEIGHT, mpp=MPP, seed=seed)


@functools.lru_cache(maxsize=4)
def pale_svs_bytes(seed: int = 0) -> bytes:
    """組織の楕円が小さいスライド．``svs_bytes`` の組織から作ったマスクは，この組織の画素をすべて覆い，その外も非背景にする（組織の検出が薄い染色を取りこぼす場合の模擬）．"""
    return build_pyramid_svs(WIDTH, HEIGHT, mpp=MPP, seed=seed, base=synth_tissue_image(WIDTH, HEIGHT, seed, radius=0.2))[0]


def mask_png(base: Image.Image, path: Path, *, shift: tuple[float, float] = (0.0, 0.0), partial: bool = False) -> None:
    ind = np.asarray(base).min(axis=2) < 250
    small = np.asarray(Image.fromarray((ind * 255).astype(np.uint8), "L").resize(MASK_SIZE, Image.NEAREST)) > 0
    arr = np.where(small, geometry.TISSUE, geometry.BACKGROUND).astype(np.uint8)
    if shift != (0.0, 0.0):
        arr = np.roll(arr, (int(shift[1] * MASK_SIZE[1]), int(shift[0] * MASK_SIZE[0])), axis=(0, 1))
    if partial:  # 位置は合っているが，組織の左半分と上の 1/4 を取りこぼしたマスク
        arr[:, : MASK_SIZE[0] // 2] = geometry.BACKGROUND
        arr[: MASK_SIZE[1] // 4] = geometry.BACKGROUND
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, "L").save(path)


def make_config(tmp_path: Path, overrides: dict | None = None) -> config.Config:
    """既定のレシピに，小さな合成データ用の値を重ねる（ローカル設定は読まない）．位置合わせの救済の規則
    （``tiling.mask_precision_min``，``tiling.align.recall_min``）は切った状態から始める（試験ごとに入れる）．"""
    base = {
        "allocation": {"totals": {"m025": 1000, "m050": 40, "m100": 1000, "m200": None}},
        "batching": {"batch_bytes": 10**12, "min_free_bytes": 1, "max_raw_batches": 2},
        "shards": {"target_bytes": 60_000},
        "idc": {"streams": 2},
        "download": {"tries": 2, "timeout_s": 10, "guard_poll_s": 0.05},
        "tiling": {"workers": 1, "mask_precision_min": None, "align": {"min_side": 500, "recall_min": None}},
    }
    merged = config.deep_merge(base, overrides or {})
    path = tmp_path / "recipe" / "tcga.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    full = config.deep_merge(yaml.safe_load(config.DEFAULT_CONFIG.read_text(encoding="utf-8")), merged)
    path.write_text(yaml.safe_dump(full), encoding="utf-8")
    return config.load_config([path], auto_local=False)


@dataclass
class Dataset:
    ws: Workspace
    server: GcsLikeServer
    manifest: pd.DataFrame
    instances: pd.DataFrame
    ids: list[str] = field(default_factory=list)


def build_dataset(
    tmp_path: Path,
    server: GcsLikeServer,
    *,
    n_slides: int = 6,
    projects: tuple[str, ...] = ("TCGA-AAA", "TCGA-BBB"),
    holdout_every: int = 3,
    overrides: dict | None = None,
    shifted: tuple[int, ...] = (),
    partial: tuple[int, ...] = (),
    pale: tuple[int, ...] = (),
    source: str = "idc",
    run_plan: bool = True,
) -> Dataset:
    """``n_slides`` 枚（``i % holdout_every == 0`` はホールドアウト）の合成データを作り，plan まで実行する．

    ``shifted`` の番号のスライドはマスクを平行移動して位置合わせに失敗させる．``partial`` はマスクが組織の一部しか覆わない（precision は高く recall は低い）．
    ``pale`` は画像の組織が小さい（マスクは標準の大きさの組織から作る）ので，IoU・precision が低く recall は高い．``source="gdc"`` なら GDC の SVS として配る（``/data/<id>``）．
    """
    work = tmp_path / "work"
    masks = tmp_path / "masks"
    cfg = make_config(tmp_path, overrides)
    ws = Workspace(root=work, cfg=cfg, masks_dir=masks)
    rows, inst_rows, ids = [], [], []
    for i in range(n_slides):
        sid = f"{i:08x}-aaaa-4bbb-8ccc-{i:012x}"
        ids.append(sid)
        data, base = svs_bytes(i % 2)
        if i in pale:
            data = pale_svs_bytes(i % 2)  # 画像は組織が小さいが，マスクは標準の組織（base）から作る
        project = projects[i % len(projects)]
        barcode = f"TCGA-XX-{i:04d}-01Z-00-DX1"
        mask_rel = f"{project.removeprefix('TCGA-')}/mask_qc/{barcode}.{sid.upper()}.svs_mask.png"
        mask_png(base, masks / mask_rel, shift=(0.35, 0.2) if i in shifted else (0.0, 0.0), partial=i in partial)
        if source == "idc":
            series, inst = f"{i:08x}-1111-4222-8333-{i:012x}", f"{i:08x}-2222-4333-8444-{i:012x}"
            path = f"/{series}/{inst}.dcm"
            server.files[path] = data
            inst_rows.append(
                {"slide_id": sid, "series_uid": f"1.2.3.{i}", "sop_instance_uid": f"1.2.3.{i}.1", "instance_uuid": inst, "instance_size": len(data),
                 "kind": "volume", "width": WIDTH, "height": HEIGHT, "pixel_spacing_um": MPP, "transfer_syntax": "x", "download": True, "url": server.url(path)}
            )
        else:
            server.files[f"/data/{sid}"] = data
        rows.append(
            {
                "slide_id": sid, "slide_barcode": barcode, "patient_id": f"TCGA-XX-{i:04d}", "project": project,
                "split": "holdout" if i % holdout_every == 0 else "pretrain", "file_name": f"{barcode}.{sid.upper()}.svs", "file_size": len(data),
                "md5sum": hashlib.md5(data).hexdigest(), "source": source, "download_bytes": len(data), "width": WIDTH, "height": HEIGHT, "mpp": MPP,
                "mask_file": mask_rel, "mask_match": "exact", "mask_mpp": MASK_MPP, "mask_width": MASK_SIZE[0], "mask_height": MASK_SIZE[1], "included": True,
                "exclude_reason": "",
            }
        )
    manifest = pd.DataFrame(rows)
    instances = pd.DataFrame(inst_rows)
    (work / "meta").mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(ws.slides_parquet)
    if len(instances):
        instances.to_parquet(ws.idc_instances_parquet)
    if run_plan:
        plan.run_plan(ws, workers=1)
    return Dataset(ws, server, manifest, instances, ids)


@dataclass
class World:
    """作業ディレクトリ・マスクの置き場・レシピの 1 組．``args`` で ``run`` などのサブコマンドの引数を作る．"""

    ws: Workspace
    recipe: Path
    ids: list[str]
    manifest: pd.DataFrame

    def args(self, **kw) -> argparse.Namespace:
        ns = dict(
            work_dir=self.ws.root, config=[self.recipe], verbose=False, masks_dir=self.ws.masks_dir, pilot=None, workers=1, streams=2,
            max_batches=None, dry_run=False, allow_missing_plan=False, retry_failed=False, retry_reason=None, allow_recipe_change=False, name=None, publish_dir=None, slide_id=None, limit=None, connections=None,
        )
        ns.update(kw)
        return argparse.Namespace(**ns)


def clone_world(pristine: Dataset, tmp_path: Path, overrides: dict | None = None) -> World:
    """``build_dataset`` で作った作業ディレクトリとマスクを ``tmp_path`` にコピーし，レシピを（上書きつきで）作り直す．"""
    work, masks = tmp_path / "work", tmp_path / "masks"
    shutil.copytree(pristine.ws.root, work)
    shutil.copytree(pristine.ws.masks_dir, masks)
    cfg = make_config(tmp_path, overrides)
    return World(Workspace(root=work, cfg=cfg, masks_dir=masks), tmp_path / "recipe" / "tcga.yaml", list(pristine.ids), pristine.manifest.copy())


def outputs_digest(root: Path) -> str:
    """シャードのバイト列とタイルの Parquet の内容のハッシュ（出力が同じかを比べる）．"""
    h = hashlib.sha256()
    for p in sorted((root / "shards").rglob("*.tar")):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes())
    for p in sorted((root / "tiles").rglob("*.parquet")):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(pd.read_parquet(p).to_csv(index=False).encode())
    return h.hexdigest()
