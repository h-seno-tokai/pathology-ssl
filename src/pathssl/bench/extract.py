"""手順 2: スライドを順にローカルの置き場に写しながら，タイルの特徴の取り出しと領域の切り出しを行う．

- タイルの特徴: 症例の分類で選んだ症例のタイル（``tiles20.parquet``）を表の順（症例 ID，番号の順）に ``batch`` 枚ずつのバッチにし，
  すべてのモデルとタグのクラストークンを一度に取り出す（float16）．バッチの番号は表の先頭から数える（推論に乱数を含むモデルの種）．
  途中で止まっても，保存したバッチの続きから再開できる（``save_every`` バッチごとに途中の結果を書く）．
- 領域: 数の回帰の症例ごとに，領域の候補（``pathssl.bench.grid.region_candidates``）から ``regions`` 個を選び，288×288 の PNG を
  ``regions40/<症例 ID>.tar`` に書く．許されたマスの一覧（``paths.allowed`` の ``<症例 ID>.parquet`` か ``.csv``．列 ``row``，``col``）が
  あればそれを使う．
- 出力（``paths.work``）: ``features/<タグ>/tiles20.pt``，``regions40/``，``regions40.parquet``（症例 ID，番号，候補の番号，左上の位置），
  ``region_cases.parquet``（症例ごとの領域の候補の数，許されたマスの数，失敗の理由）．
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch

from pathssl.bench import grid as G
from pathssl.bench import images as I
from pathssl.bench.cases import read_record
from pathssl.bench.encoders import Encoder
from pathssl.bench.staging import staged


def save_features(path: Path, case_ids: list[str], feat: torch.Tensor, meta: dict | None = None) -> None:
    """症例ごとの特徴 (症例, タイル, D)（float16）を書く．"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    torch.save({"case_id": list(case_ids), "feat": feat.half().contiguous(), "meta": meta or {}}, tmp)
    tmp.replace(path)


def load_features(path: Path) -> tuple[list[str], torch.Tensor, dict]:
    d = torch.load(path, map_location="cpu", weights_only=False)
    return d["case_id"], d["feat"], d.get("meta", {})


@dataclass
class TileFeatureWriter:
    """表の順のタイルを batch 枚ずつモデルに通し，タグごとの特徴を溜める．"""

    encoders: list[Encoder]
    batch: int
    device: torch.device
    done_batches: int = 0
    feats: dict[str, list[torch.Tensor]] = field(default_factory=dict)
    _buf: list = field(default_factory=list)

    def add(self, images: list) -> None:
        self._buf.extend(images)
        while len(self._buf) >= self.batch:
            self._run(self._buf[: self.batch])
            self._buf = self._buf[self.batch:]

    def flush(self) -> None:
        if self._buf:
            self._run(self._buf)
            self._buf = []

    def _run(self, images: list) -> None:
        x = I.to_input(images).to(self.device, non_blocking=True)
        for enc in self.encoders:
            for tag in enc.tags:
                out = enc(x, tag, self.done_batches)
                self.feats.setdefault(tag.name, []).append(out["cls"].half().cpu())
        self.done_batches += 1


def _partial_paths(work: Path) -> tuple[Path, Path]:
    return work / "features" / "_partial.pt", work / "features" / "_partial.json"


def run_extract(cases: pd.DataFrame, tiles: pd.DataFrame, encoders: list[Encoder], *, slides_dir: Path, records_dir: Path,
                work: Path, stage_dir: Path, allowed_dir: Path | None, device: torch.device, n_regions: int = 25,
                batch: int = 256, save_every: int = 20, ahead: int = 4, workers: int = 2,
                slide_suffix: str = ".svs", log=print) -> None:
    import openslide

    work = Path(work)
    cls_ids = sorted(cases.case_id[cases.cls_selected.astype(bool)])
    cnt_ids = set(cases.case_id[cases.cnt_fold > 0])
    tiles = tiles.set_index("case_id").loc[cls_ids].reset_index() if cls_ids else tiles.iloc[:0]
    n_per = tiles.groupby("case_id").size()
    if len(n_per) and n_per.nunique() != 1:
        raise ValueError("症例ごとのタイルの数がそろっていない")
    per = int(n_per.iloc[0]) if len(n_per) else 0
    offset = {cid: i * per for i, cid in enumerate(cls_ids)}  # 症例の最初のタイルの表の番号

    # 途中からの再開
    writer = TileFeatureWriter(encoders, batch, device)
    p_pt, p_js = _partial_paths(work)
    start = 0
    if p_js.is_file() and p_pt.is_file():
        state = json.loads(p_js.read_text())
        writer.done_batches = int(state["done_batches"])
        writer.feats = {k: [v] for k, v in torch.load(p_pt, weights_only=False).items()}
        start = writer.done_batches * batch
        log(f"再開: {writer.done_batches} バッチ（{start} タイル）まで済み")
    tags = [t.name for e in encoders for t in e.tags]
    if all((work / "features" / t / "tiles20.pt").is_file() for t in tags):
        start = len(cls_ids) * per  # 特徴はすべて済み

    last_saved = writer.done_batches
    region_rows, region_cases = [], []
    reg_dir = work / "regions40"
    need = []
    for cid in sorted(set(cls_ids) | cnt_ids):
        todo_tiles = cid in offset and offset[cid] + per > start
        todo_regions = cid in cnt_ids and not (reg_dir / f"{cid}.tar").is_file()
        if todo_tiles or todo_regions:
            need.append((cid, Path(slides_dir) / f"{cid}{slide_suffix}"))
    log(f"写すスライド: {len(need)} 枚")

    for k, item in enumerate(staged(need, stage_dir, ahead=ahead, workers=workers)):
        cid = item.case_id
        if item.path is None:
            log(f"{cid}: 写せなかった（{item.error}）")
            region_cases.append({"case_id": cid, "error": item.error})
            continue
        slide = openslide.OpenSlide(str(item.path))
        try:
            if cid in offset and offset[cid] + per > start:
                t = tiles[tiles.case_id == cid].sort_values("tile")
                skip = max(0, start - offset[cid])
                imgs = [I.read_tile(slide, x, y) for x, y in zip(t.x.to_numpy()[skip:], t.y.to_numpy()[skip:])]
                writer.add(imgs)
                # 溜めたまま通していないタイルは，再開のときに読み直す（保存するのは通したバッチまで）
                if writer.done_batches - last_saved >= save_every:
                    _save_partial(writer, p_pt, p_js)
                    last_saved = writer.done_batches
            if cid in cnt_ids and not (reg_dir / f"{cid}.tar").is_file():
                rows, info = _regions(slide, cid, records_dir, allowed_dir, n_regions)
                if rows:
                    I.write_region_tar(reg_dir / f"{cid}.tar", [(r.pop("_name"), r.pop("_png")) for r in rows])
                region_rows.extend(rows)
                region_cases.append(info)
        finally:
            slide.close()
        if (k + 1) % 50 == 0:
            log(f"{k + 1}/{len(need)} 枚")
    writer.flush()

    for tag, parts in writer.feats.items():
        f = torch.cat(parts)
        if len(f) != len(cls_ids) * per:
            raise RuntimeError(f"{tag}: タイルの数が合わない（{len(f)} != {len(cls_ids) * per}）")
        save_features(work / "features" / tag / "tiles20.pt", cls_ids, f.view(len(cls_ids), per, -1),
                      {"batch": batch, "tiles_per_case": per})
    p_pt.unlink(missing_ok=True)
    p_js.unlink(missing_ok=True)
    _append_table(work / "regions40.parquet", pd.DataFrame(region_rows), ["case_id", "index"])
    _append_table(work / "region_cases.parquet", pd.DataFrame(region_cases), ["case_id"])


def _save_partial(writer: TileFeatureWriter, p_pt: Path, p_js: Path) -> None:
    p_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: torch.cat(v) for k, v in writer.feats.items()}, p_pt.with_suffix(".part"))
    p_pt.with_suffix(".part").replace(p_pt)
    p_js.write_text(json.dumps({"done_batches": writer.done_batches}))


def _regions(slide, cid: str, records_dir: Path, allowed_dir: Path | None, n_regions: int):
    rec = read_record(Path(records_dir) / f"{cid}.json")
    scale, _ = G.mask_scale(rec.w0, rec.h0, rec.mpp0, rec.mask_mpp, rec.mask_size)
    allowed = None
    info: dict = {"case_id": cid, "error": ""}
    if allowed_dir is not None:
        p = Path(allowed_dir) / f"{cid}.parquet"
        if not p.is_file():
            p = p.with_suffix(".csv")
        if not p.is_file():
            info["error"] = info["error"] or "許されたマスの一覧がない"
            return [], info
        cells = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
        allowed = G.allowed_grid(zip(cells["row"], cells["col"]))
        info["n_allowed_cells"] = int(allowed.sum())
    mask = G.load_mask(rec.mask_file)
    cands = G.region_candidates(mask, rec.w0, rec.h0, scale, allowed)
    info["n_region_cand"] = len(cands)
    idx = G.choose(cands, cid, n_regions, G.REGION_SALT, G.REGION_CODE)
    rows = []
    for i, c in enumerate(idx):
        x, y = int(cands.x[c]), int(cands.y[c])
        rows.append({"case_id": cid, "index": i, "cand": int(c), "x": x, "y": y,
                     "_name": I.region_name(cid, i), "_png": I.png_bytes(I.read_region(slide, x, y))})
    return rows, info


def _append_table(path: Path, new: pd.DataFrame, keys: list[str]) -> None:
    """既存の表に足す（同じキーの行は新しい方を残す）．"""
    if new.empty:
        return
    if path.is_file():
        old = pd.read_parquet(path)
        new = pd.concat([old, new], ignore_index=True).drop_duplicates(keys, keep="last")
    new.sort_values(keys).reset_index(drop=True).to_parquet(path)
