"""固定したタイルでの途中の評価．

固定するタイル（``build_probe_set``）:

- ホールドアウトから，がん種と倍率の組ごとに 64 枚．できるだけ多くのスライドから 1 枚ずつ取る．
- 交差ブロック（予約したスライド）から，マス（施設 × がん種）と倍率の組ごとに 16 枚．タイルのないマスと倍率の組は除く．
- タイルの中央の 224×224 を切り出して uint8 で保存する．うち 16 枚（4 がん種 × 4 倍率）はトークンごとの地図に使う．

途中の評価（``Probe.evaluate``）は，teacher の backbone に固定したタイルを通し，次を記録する:

- ホールドアウトの分: 倍率ごとの実効的な次元と，タイル単位の k 近傍法でがん種を当てる率（同じ患者は近傍から除く）．
- 交差ブロックの分: 同じがん種の中で施設を当てる率と，同じ施設の中でがん種を当てる率．
- MoE のモデル: ブロックごとに，選ばれたエキスパートと倍率・がん種・臓器・施設の相互情報量を選び方のエントロピーで割った値．
  交差ブロックの分では，同じがん種の中での施設との値と，同じ施設の中でのがん種との値．地図の 16 枚には，各パッチで得点の
  最も高いエキスパートを色で重ねた画像．
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from pathssl.eval.encoders import encode, module_kind
from pathssl.eval.metrics import effective_rank_centered, knn_balanced_accuracy
from pathssl.train.augment import MEAN, STD
from pathssl.train.data import MAG_NAMES, MAGCODES, ShardIndex, SlideTable, TileReader, decode_jpeg
from pathssl.train.records import Recorder, conditional_mi, normalized_mi

PALETTE = np.array([
    [31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40], [148, 103, 189], [140, 86, 75],
    [227, 119, 194], [127, 127, 127], [188, 189, 34], [23, 190, 207], [174, 199, 232], [255, 187, 120],
    [152, 223, 138], [255, 152, 150], [197, 176, 213], [196, 156, 148],
], dtype=np.float32)


def spread_pick(rows: np.ndarray, slide_of_row: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """候補の行から n 個を，できるだけ多くのスライドから 1 個ずつ（足りなければ 2 個目，…）取る．"""
    if len(rows) == 0:
        return rows
    df = pd.DataFrame({"row": rows, "slide": slide_of_row, "u": rng.random(len(rows))})
    order = {s: i for i, s in enumerate(rng.permutation(df["slide"].unique()))}
    df["slide_rank"] = df["slide"].map(order)
    df = df.sort_values(["slide", "u"])
    df["k"] = df.groupby("slide").cumcount()
    df = df.sort_values(["k", "slide_rank"])
    return df["row"].to_numpy()[:n]


def build_probe_set(slides: SlideTable, holdout: dict[str, ShardIndex], pretrain: dict[str, ShardIndex],
                    reserved_cells: pd.DataFrame, out: Path, seed: int = 0, n_holdout: int = 64,
                    n_crossed: int = 16, size: int = 224) -> dict:
    """固定するタイルを選んで読み，``out``（torch.save）に書く．``reserved_cells`` は予約したスライドの
    ``slide_id``，``institution``，``project`` の表．"""
    rng = np.random.default_rng(seed)
    picks: list[tuple[str, str, np.ndarray, int]] = []  # (split, magcode, rows, part)
    for m in MAGCODES:
        idx = holdout[m]
        proj = slides.project[idx.slide]
        for p in np.unique(proj):
            rows = np.flatnonzero(proj == p)
            picks.append(("holdout", m, spread_pick(rows, idx.slide[rows], n_holdout, rng), 0))
    res = reserved_cells.assign(slide=slides.lookup(reserved_cells["slide_id"].tolist()))
    for m in MAGCODES:
        idx = pretrain[m]
        for _, cell in res.groupby(["institution", "project"]):
            rows = np.flatnonzero(np.isin(idx.slide, cell["slide"].to_numpy()))
            if len(rows):
                picks.append(("pretrain", m, spread_pick(rows, idx.slide[rows], n_crossed, rng), 1))

    imgs, mag, slide, part = [], [], [], []
    for split, m, rows, pt in picks:
        idx = (holdout if split == "holdout" else pretrain)[m]
        reader = TileReader(idx)
        for r in rows:
            im = decode_jpeg(reader.read(int(r)))
            h, w = im.shape[-2:]
            top, left = (h - size) // 2, (w - size) // 2
            imgs.append(im[:, top:top + size, left:left + size].clone())
            mag.append(MAGCODES.index(m))
            slide.append(int(idx.slide[r]))
            part.append(pt)
        reader.close()
    slide = np.asarray(slide)
    mag = np.asarray(mag)
    part = np.asarray(part)
    # 地図の 16 枚: ホールドアウトのタイルの多い 4 がん種 × 4 倍率の，最初の 1 枚
    proj = slides.project[slide]
    top4 = pd.Series(proj[part == 0]).value_counts().index[:4]
    map_idx = [int(np.flatnonzero((part == 0) & (proj == p) & (mag == mi))[0]) for p in top4 for mi in range(4)
               if np.any((part == 0) & (proj == p) & (mag == mi))]
    data = {
        "images": torch.stack(imgs), "mag": torch.from_numpy(mag), "part": torch.from_numpy(part),
        "slide_id": [str(slides.slide_ids[s]) for s in slide],
        "project": torch.from_numpy(slides.project[slide]), "organ": torch.from_numpy(slides.organ[slide]),
        "institution": torch.from_numpy(slides.institution[slide]), "patient": torch.from_numpy(slides.patient[slide]),
        "project_names": slides.project_names, "organ_names": slides.organ_names,
        "institution_names": slides.institution_names, "map_idx": torch.tensor(map_idx), "seed": seed,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    torch.save(data, tmp)
    tmp.replace(out)
    return data


def _route_counts(records, n_tiles: int, n_experts: int, skip: int) -> dict[tuple[int, int], Tensor]:
    """MoE の記録から，(ブロック, 反復) ごとのタイル × エキスパートの回数（パッチのトークンだけ）．"""
    out: dict[tuple[int, int], Tensor] = {}
    for block, recs in records:
        for r in recs:
            topi = r.topi[:, skip:]  # (b, N, k)
            b = topi.shape[0]
            rows = r.rows if r.rows is not None else None
            img = torch.arange(b, device=topi.device).view(-1, 1, 1).expand_as(topi)
            c = torch.bincount((img * n_experts + topi).reshape(-1), minlength=b * n_experts).view(b, n_experts)
            key = (block, r.iteration)
            if key not in out:
                out[key] = torch.zeros(n_tiles, n_experts, dtype=torch.long, device=topi.device)
            if rows is None:
                raise RuntimeError("固定したタイルの評価では行の番号が要る")
            out[key].index_add_(0, rows, c)
    return out


def _table(counts: Tensor, groups: Tensor, n_groups: int) -> np.ndarray:
    t = torch.zeros(n_groups, counts.shape[1], dtype=torch.long, device=counts.device)
    t.index_add_(0, groups, counts)
    return t.cpu().numpy()


class Probe:
    def __init__(self, path: Path, device: torch.device, batch: int = 256, mmap: bool = False):
        """``mmap`` なら画像をファイルの写像のまま持つ（同じ計算機の学習のプロセスがページキャッシュの 1 つを共有する．
        pin しない．値は変わらない）．"""
        d = torch.load(path, map_location="cpu", weights_only=False, mmap=mmap)
        self.images = d["images"].pin_memory() if torch.cuda.is_available() and not mmap else d["images"]
        self.device = device
        self.batch = batch
        self.attr = {k: d[k].to(device) for k in ("mag", "part", "project", "organ", "institution", "patient")}
        self.map_idx = d["map_idx"].tolist()
        self.n = self.images.shape[0]

    @torch.no_grad()
    def features(self, backbone, iters: int | None = None, routes: bool = True):
        mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)
        kind = module_kind(backbone)  # 外のモデル（Virchow2，UNI2-h など）は MoE の記録を持たない
        moe = backbone.moe_layers() if routes and kind == "vit" else []
        feats, means = [], []
        records: list[tuple[int, list]] = [(i, []) for i, _ in moe]
        for a in range(0, self.n, self.batch):
            b = min(self.n, a + self.batch)
            x = (self.images[a:b].to(self.device, non_blocking=True).float() / 255 - mean) / std
            if moe:
                backbone.set_route_recording(True, keep_topi=True)
            out = encode(backbone, x, kind=kind) if kind != "vit" else encode(backbone, x, iters=iters)
            feats.append(out["cls"].float())
            means.append(out["patch"].float().mean(1))
            rows = torch.arange(a, b, device=self.device)
            if moe:
                for (i, recs), (_, got) in zip(records, backbone.route_records()):
                    for r in got:
                        r.rows = rows if r.rows is None else rows[r.rows]
                        recs.append(r)
                backbone.set_route_recording(False)
        self.last_means = torch.cat(means)
        return torch.cat(feats), records

    @torch.no_grad()
    def evaluate(self, backbone, step: int, rec: Recorder, rd_iters: list[int] | None = None) -> dict[str, float]:
        was = backbone.training
        backbone.eval()
        a = self.attr
        hold, cross = a["part"] == 0, a["part"] == 1
        out: dict[str, float] = {}
        feats, records = self.features(backbone)
        means = self.last_means
        # 次元の指標: ホールドアウトのすべてのタイル（倍率をまとめる）で，列ごとに中心化して測る RankMe（枚数が次元の
        # RANK_MIN_RATIO 倍に足りなければ記録しない．倍率ごとの枚数では次元より十分多くならない）
        for prefix, z in (("probe", feats), ("probe_mean", means)):
            rk = effective_rank_centered(z[hold])
            if rk is not None:
                out[f"{prefix}/rankme_centered"] = rk
        for mi, name in enumerate(MAG_NAMES):
            sel = hold & (a["mag"] == mi)
            if sel.any():
                out[f"probe/knn_project/{name}"] = knn_balanced_accuracy(feats[sel], a["project"][sel], a["patient"][sel])
                # パッチのトークンの平均の特徴（JEPA の系統と同じ物差しで比べるため）
                out[f"probe_mean/knn_project/{name}"] = knn_balanced_accuracy(means[sel], a["project"][sel],
                                                                                a["patient"][sel])
            sel = cross & (a["mag"] == mi)
            if sel.any():
                out[f"probe/inst_given_project/{name}"] = knn_balanced_accuracy(
                    feats[sel], a["institution"][sel], a["patient"][sel], strata=a["project"][sel])
                out[f"probe/project_given_inst/{name}"] = knn_balanced_accuracy(
                    feats[sel], a["project"][sel], a["patient"][sel], strata=a["institution"][sel])
                out[f"probe_mean/inst_given_project/{name}"] = knn_balanced_accuracy(
                    means[sel], a["institution"][sel], a["patient"][sel], strata=a["project"][sel])
        if records:
            spec = backbone.spec
            counts = _route_counts(records, self.n, spec.moe.n_experts, spec.n_prefix)
            for (block, it), c in counts.items():
                tag = f"b{block:02d}" + (f"_i{it}" if it else "")
                hc = c[hold]
                for kind in ("mag", "project", "organ", "institution"):
                    g = a[kind][hold]
                    out[f"probe_route/{kind}/{tag}"] = normalized_mi(_table(hc, g, int(a[kind].max()) + 1))
                cc = c[cross]
                inst, proj = a["institution"][cross], a["project"][cross]
                key = inst * (int(proj.max()) + 1) + proj
                cell_ids, inv = torch.unique(key, return_inverse=True)
                t = _table(cc, inv, len(cell_ids))
                ids = cell_ids.cpu().numpy()
                n_proj = int(proj.max()) + 1
                out[f"probe_route/inst_given_project/{tag}"] = conditional_mi(t, ids % n_proj)
                out[f"probe_route/project_given_inst/{tag}"] = conditional_mi(t, ids // n_proj)
            self._maps(records, step, rec, spec.n_prefix)
        if rd_iters:
            # 反復回数ごとの特徴の指標と，初期状態 s0 だけを変えたときの同じタイルの特徴の類似度（1 に近いほど s0 によらない）
            prev = backbone.state_generator
            for r in rd_iters:
                fs = []
                for seed in (1, 2):
                    backbone.state_generator = torch.Generator(device=self.device).manual_seed(seed)
                    fs.append(self.features(backbone, iters=r, routes=False)[0])
                f = fs[0]
                rk = effective_rank_centered(f[hold])
                if rk is not None:
                    out[f"probe_iters/rankme_centered/r{r}"] = rk
                out[f"probe_iters/knn_project/r{r}"] = knn_balanced_accuracy(f[hold], a["project"][hold],
                                                                              a["patient"][hold])
                out[f"probe_iters/state_consistency/r{r}"] = float(
                    torch.nn.functional.cosine_similarity(fs[0][hold], fs[1][hold], dim=-1).mean())
            backbone.state_generator = prev
        rec.write_scalars(step, out)
        backbone.train(was)
        return out

    def _maps(self, records, step: int, rec: Recorder, skip: int) -> None:
        """地図の 16 枚に，各パッチで得点の最も高いエキスパートを色で重ねた画像を，ブロックごとに 1 枚にまとめて載せる．"""
        if not self.map_idx or not rec.enabled:
            return
        idx = torch.tensor(self.map_idx, device=self.device)
        tiles = self.images[self.map_idx].float().numpy().transpose(0, 2, 3, 1)  # (n, H, W, 3)
        n, h, w = tiles.shape[:3]
        cols = 4
        nrows = (n + cols - 1) // cols
        for block, recs in records:
            imgs = tiles.copy()
            for r in recs:
                if r.iteration > 1:
                    continue
                pos = torch.nonzero(r.rows.view(-1, 1) == idx.view(1, -1))
                if pos.numel() == 0:
                    continue
                top1 = r.topi[pos[:, 0], skip:, 0].cpu().numpy()  # (m, パッチ数)
                g = int(round(np.sqrt(top1.shape[1])))
                cell = h // g
                for j, which in zip(range(len(top1)), pos[:, 1].cpu().numpy()):
                    col = PALETTE[top1[j].reshape(g, g)].repeat(cell, 0).repeat(cell, 1)
                    imgs[which, :g * cell, :g * cell] = 0.5 * tiles[which, :g * cell, :g * cell] + 0.5 * col
            canvas = np.zeros((nrows * h, cols * w, 3), dtype=np.uint8)
            for j in range(n):
                canvas[(j // cols) * h:(j // cols + 1) * h, (j % cols) * w:(j % cols + 1) * w] = imgs[j].astype(np.uint8)
            rec.add_image(f"probe_map/b{block:02d}", canvas, step)
