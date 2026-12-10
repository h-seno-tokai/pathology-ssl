"""症例のラベルと細胞核の種類による途中の評価（``log.probe_extra_every`` ごと．固定したタイルの ``Probe`` とは別）．

``LabelProbe``（``paths.probe_labels``）: 症例（群）ごとに同じ枚数のタイルと，課題ごとの症例のラベルを持つファイル
（学習中の評価で測る課題は課題の表 ``case_label`` の ``light.tasks``．集合にほかの課題があっても測らない）
（images (N,3,S,S) uint8，group (N,)，group_names，tasks {名前: {labels (N,)（-1 は対象外），classes}}）．
teacher の backbone の画像全体の特徴（``cls``．CAPI 型では predictor で束ねた表現）とパッチのトークンの平均について，
入力の大きさ（``probe_extra.label_sizes``．S より小さければ中央を切り出す）ごとに次を記録する
（``probe_extra.label_per_group`` を与えると，症例ごとに保存した順の先頭のその枚数だけを使う）:

- ``probe_label/<課題>_tile/r<大きさ>``: タイル単位の k 近傍（同じ症例のタイルは近傍から除く）の balanced accuracy．
- ``probe_label/<課題>_case/r<大きさ>``: 症例ごとにタイルの特徴（正規化したもの）を平均し，症例の単位で
  1 つ抜きの k 近傍（k は ``probe_extra.case_k``）の balanced accuracy．
- パッチのトークンの平均は ``probe_label_mean/`` に同じ名前で．

``NucleusProbe``（``paths.probe_nuclei``．``pathssl-patch nuclei-prepare`` の出力）: 細胞核の種類の分類
（``pathssl.patch.nucleus_types``）を途中で回せる軽さにしたもの．本評価と次の点が違うので，値は本評価と一致しない．

- 学習用の切り出しは画像 1 枚あたり ``nuclei_n_crops`` 個（本評価は 32）で，回転と反転は ``nuclei_dihedral`` の変換だけ．
- 予測の切り出しは核ごとでなく，画像を ``nuclei_size`` の窓で覆う格子（両端を含む等間隔．窓の数は 1 辺あたり ⌈(W-S)/(S/2)⌉+1）で，
  核ごとに，箱が収まる窓のうち中心が重心に最も近い窓の特徴を使う．
- C の候補は ``nuclei_c``（数個）．C は本評価と同じく，組（``probe_extra.nuclei_folds``）ごとに学習用の症例を ``inner`` 組
  （既定 2．本評価は 4）に分けた内側の交差検証の Macro-F1 の平均で選び，学習用のすべてで学習し直して評価用の核を予測する
  （``pathssl.patch.nucleus_types.run``．評価用の組は C の選択に使わない）．

記録は ``probe_nuclei/macro_f1``，``probe_nuclei/accuracy``（組の平均）と ``probe_nuclei/log10_c``（組ごとに選んだ C の
log10 の平均）．

``SegPathProbe``（``paths.probe_segpath``．``pathssl-patch segpath-mini`` の出力）: SegPath の 1 つの課題の
画素ごとの分類を，元の画像を減らして途中で回せる軽さにしたもの（クラスの説明を参照）．
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor

from pathssl.eval.encoders import encode, module_kind
from pathssl.eval.metrics import balanced_accuracy, knn_balanced_accuracy, knn_predict
from pathssl.train.augment import MEAN, STD


def _normalize(x: Tensor) -> Tensor:
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x.float() / 255.0 - mean) / std


def case_knn_balanced_accuracy(z: Tensor, labels: Tensor, k: int = 10) -> float:
    """症例の特徴 (G, D) で，1 つ抜きの k 近傍の balanced accuracy（自分自身だけを除く）．"""
    if len(z) < 2:
        return float("nan")
    ids = torch.arange(len(z), device=z.device)
    pred = knn_predict(z, labels, ids, k=k)
    y, p = labels.cpu().numpy(), pred.cpu().numpy()
    keep = p >= 0
    return balanced_accuracy(y[keep], p[keep])


class LabelProbe:
    def __init__(self, path: Path, device: torch.device, sizes: Sequence[int] = (224,), batch: int = 128,
                 case_k: int = 10, per_group: int | None = None, mag: str = "20x", tasks: Sequence[str] | None = None,
                 mmap: bool = False):
        """``tasks`` を与えたら，集合の課題のうちその名前の課題だけを測る（集合に無い名前は止める）．``mmap`` なら画像を
        ファイルの写像のまま持つ（pin しない．同じ計算機のプロセスがページキャッシュを共有する．値は変わらない）．"""
        from pathssl.eval.label_set import MAGS, file_mag

        d = torch.load(path, map_location="cpu", weights_only=False, mmap=mmap)
        if mag not in MAGS:
            raise ValueError(f"mag は {' か '.join(MAGS)}: {mag!r}")
        if file_mag(d) != mag:  # 本番と同じ前処理で作った集合か（pathssl.eval.label_set）
            raise ValueError(f"{path} のタイルの倍率は {file_mag(d)}（評価の倍率 {mag} と違う．"
                             "pathssl.eval.label_set.build_label_set で作り直すか，probe_extra.label_mag を合わせる）")
        self.mag = mag
        keep = torch.ones(len(d["group"]), dtype=torch.bool)
        if per_group:  # 症例ごとに保存した順の先頭 per_group 枚だけを使う
            g = d["group"]
            order = torch.argsort(g, stable=True)
            first = torch.zeros(int(g.max()) + 2, dtype=torch.long)
            first[1:] = torch.bincount(g, minlength=int(g.max()) + 1).cumsum(0)
            rank = torch.empty_like(g)
            rank[order] = torch.arange(len(g)) - first[g[order]]
            keep = rank < per_group
        if mmap and bool(keep.all()):
            self.images = d["images"]  # 写さない
        else:
            self.images = d["images"][keep]
            if torch.cuda.is_available() and not mmap:
                self.images = self.images.pin_memory()
        self.group = d["group"][keep].to(device)
        self.n_groups = int(self.group.max()) + 1
        if tasks is not None:
            missing = sorted(set(tasks) - set(d["tasks"]))
            if missing:
                raise ValueError(f"{path} に課題 {missing} が無い（ある課題は {sorted(d['tasks'])}）")
        self.tasks = {name: t["labels"][keep].to(device) for name, t in d["tasks"].items()
                      if tasks is None or name in tasks}
        s = self.images.shape[-1]
        self.sizes = [int(x) for x in sizes]
        if any(x > s for x in self.sizes):
            raise ValueError(f"入力の大きさ {self.sizes} が保存したタイル（{s}）より大きい")
        self.device, self.batch, self.case_k = device, batch, case_k

    @torch.no_grad()
    def features(self, backbone, size: int) -> tuple[Tensor, Tensor]:
        """(画像全体の特徴，パッチのトークンの平均)．それぞれ (N, D)，float32．"""
        s = self.images.shape[-1]
        top = (s - size) // 2
        cls, mean = [], []
        for a in range(0, len(self.images), self.batch):
            x = self.images[a:a + self.batch, :, top:top + size, top:top + size].to(self.device, non_blocking=True)
            out = encode(backbone, _normalize(x), kind=module_kind(backbone))
            cls.append(out["cls"].float())
            mean.append(out["patch"].float().mean(1))
        return torch.cat(cls), torch.cat(mean)

    def _case_means(self, z: Tensor) -> Tensor:
        z = F.normalize(z, dim=-1)
        acc = torch.zeros(self.n_groups, z.shape[1], device=z.device)
        acc.index_add_(0, self.group, z)
        return acc / torch.bincount(self.group, minlength=self.n_groups).clamp_min(1).unsqueeze(1).float()

    @torch.no_grad()
    def evaluate(self, backbone) -> dict[str, float]:
        out: dict[str, float] = {}
        case_labels = {}
        for name, y in self.tasks.items():
            yc = torch.full((self.n_groups,), -1, dtype=torch.long, device=self.device)
            yc[self.group] = y  # 症例の中でラベルは同じ
            case_labels[name] = yc
        for size in self.sizes:
            feats = dict(zip(("probe_label", "probe_label_mean"), self.features(backbone, size)))
            for prefix, z in feats.items():
                zc = self._case_means(z)
                for name, y in self.tasks.items():
                    keep = y >= 0
                    out[f"{prefix}/{name}_tile/r{size}"] = knn_balanced_accuracy(z[keep], y[keep], self.group[keep])
                    yc = case_labels[name]
                    kc = yc >= 0
                    out[f"{prefix}/{name}_case/r{size}"] = case_knn_balanced_accuracy(zc[kc], yc[kc], self.case_k)
        return out


class NucleusProbe:
    def __init__(self, path: Path, folds: Sequence[Sequence[str]], device: torch.device, size: int = 224,
                 n_crops: int = 8, dihedral: Sequence[int] = (0, 5), n_pixels: int = 64,
                 c: float | Sequence[float] = (3.7e-5, 1.4e-3, 5.2e-2, 1.93),
                 seed: int = 0, batch: int = 64, max_iter: int = 300, inner: int = 2):
        from pathssl.patch import nucleus_types as N

        d = torch.load(path, map_location="cpu", weights_only=False)
        self.N, self.data = N, d
        self.folds = [list(f) for f in folds]
        if not self.folds:
            raise ValueError("probe_extra.nuclei_folds がない")
        cs = [c] if isinstance(c, (int, float)) else list(c)
        self.size, self.cs, self.batch, self.max_iter = size, sorted(float(x) for x in cs), batch, max_iter
        self.inner, self.seed = inner, seed
        self.device = device
        plan = N.train_plan(d, size, n_crops, n_pixels, seed)
        keep = np.isin(plan["t"], np.asarray(list(dihedral)))
        self.plan = {k: v[keep] for k, v in plan.items()}
        self.eplan = self._grid_plan(d, size)
        self.images = torch.from_numpy(d["images"]).permute(0, 3, 1, 2).contiguous().to(device)  # 数十 MB
        nuc = pd.DataFrame(d["nuclei"])
        self.k = len(d["classes"])
        self.nuc_case = nuc.case.to_numpy()
        self.nuc_label = nuc.label.to_numpy()
        missing = set(c for f in self.folds for c in f) - set(self.nuc_case)
        if missing:
            raise ValueError(f"組の症例がデータにない: {sorted(missing)}")

    @staticmethod
    def _grid_plan(d: dict, size: int) -> dict:
        """画像を覆う窓の格子と，核ごとの窓．"""
        nuc = pd.DataFrame(d["nuclei"])
        h, w = d["images"].shape[1:3]

        def starts(n: int) -> np.ndarray:
            if n <= size:
                return np.zeros(1, dtype=int)
            m = int(np.ceil((n - size) / (size / 2))) + 1
            return np.round(np.linspace(0, n - size, m)).astype(int)

        ys, xs = starts(h), starts(w)
        win = [(i, y, x) for i in range(len(d["images"])) for y in ys for x in xs]
        win_img = np.array([a[0] for a in win])
        win_y = np.array([a[1] for a in win])
        win_x = np.array([a[2] for a in win])
        per_img = len(ys) * len(xs)
        choose = np.empty(len(nuc), dtype=np.int64)
        for j, r in enumerate(nuc.itertuples()):
            cand = np.arange(int(r.image) * per_img, (int(r.image) + 1) * per_img)
            ok = (win_x[cand] <= r.left) & (win_x[cand] + size - 1 >= r.right) & \
                 (win_y[cand] <= r.top) & (win_y[cand] + size - 1 >= r.bottom)
            if not ok.any():
                raise ValueError(f"核 {j} の箱が収まる窓がない（窓 {size}）")
            cand = cand[ok]
            dist = (win_y[cand] + size / 2 - r.cy) ** 2 + (win_x[cand] + size / 2 - r.cx) ** 2
            choose[j] = cand[int(np.argmin(dist))]
        return {"image": win_img, "y0": win_y, "x0": win_x, "nucleus_window": choose}

    @torch.no_grad()
    def _grids(self, backbone, img, y0, x0, t) -> Tensor:
        """切り出しのパッチトークンの格子 (n, D, g, g)（float16，GPU）．"""
        N, size = self.N, self.size
        images = self.images
        out = []
        for a in range(0, len(img), self.batch):
            s = slice(a, a + self.batch)
            crops = []
            for i in range(len(img[s])):
                c = images[img[s][i], :, y0[s][i]:y0[s][i] + size, x0[s][i]:x0[s][i] + size]
                crops.append(N.dihedral(c, int(t[s][i])) if t is not None else c)
            x = _normalize(torch.stack(crops))
            patch = encode(backbone, x, kind=module_kind(backbone))["patch"]
            out.append(N.probe.token_grid(patch.float()).half())
        return torch.cat(out)

    @torch.no_grad()
    def evaluate(self, backbone) -> dict[str, float]:
        N, probe = self.N, self.N.probe
        p, e, d = self.plan, self.eplan, self.data
        dev = self.device
        g = self._grids(backbone, p["image"], p["y0"], p["x0"], p["t"])
        ftrain = torch.cat([probe.sample_pixels(g[a:a + 256].float(), torch.from_numpy(p["yx"][a:a + 256]).to(dev),
                                                self.size) for a in range(0, len(g), 256)]).reshape(-1, g.shape[1])
        pix_nuc = torch.from_numpy(p["nucleus"].reshape(-1)).to(dev)
        pix_lab = torch.from_numpy(p["label"].reshape(-1)).to(dev)
        del g
        gw = self._grids(backbone, e["image"], e["y0"], e["x0"], None)
        off, pix = d["pix_off"], d["pix"]
        nw = e["nucleus_window"]
        cnt = np.diff(off)
        feats = []
        for a in range(0, len(nw), 256):  # 核を 256 個ずつ，輪郭の中の画素を詰めて一度に補間する
            j = np.arange(a, min(a + 256, len(nw)))
            yx = np.zeros((len(j), cnt[j].max(), 2), dtype=np.int64)
            for r, jj in enumerate(j):
                yx[r, :cnt[jj]] = pix[off[jj]:off[jj + 1]].astype(np.int64) - np.array([e["y0"][nw[jj]], e["x0"][nw[jj]]])
            f = probe.sample_pixels(gw[torch.from_numpy(nw[j]).to(dev)].float(), torch.from_numpy(yx).to(dev), self.size)
            feats += [f[r, :cnt[jj]] for r, jj in enumerate(j)]
        feval = torch.cat(feats)
        eval_nuc = torch.from_numpy(np.repeat(np.arange(len(off) - 1), np.diff(off))).to(dev)
        del gw
        # 本番（pathssl.patch.nucleus_types.run）と同じ流れ: 組ごとに，学習用の症例を inner 組に分けた交差検証の Macro-F1 の
        # 平均で C を選び（評価用の組は見ない），学習用のすべてで学習し直して評価用の核を予測する
        r = N.run(d, p, ftrain, feval, self.folds, dev, self.cs, inner=self.inner, seed=self.seed,
                  max_iter=self.max_iter, log=lambda s: None)
        f = r["folds"]
        return {"probe_nuclei/macro_f1": float(f.macro_f1.mean()), "probe_nuclei/accuracy": float(f.accuracy.mean()),
                "probe_nuclei/log10_c": float(np.log10(f.C.to_numpy()).mean())}


# SegPath の課題（圧縮ファイルの名前）→ 学習中の評価の記録の名前（probe_extra/<名前>/dice）．平滑筋は前からの名前のまま
SEGPATH_NAMES = {"panCK_Epithelium": "segpath_epithelium", "aSMA_SmoothMuscle": "segpath_smooth",
                 "CD235a_RBC": "segpath_rbc", "ERG_Endothelium": "segpath_endothelium",
                 "CD45RB_Leukocyte": "segpath_leukocyte", "CD3CD20_Lymphocyte": "segpath_lymphocyte",
                 "MNDA_MyeloidCell": "segpath_myeloid", "MIST1_PlasmaCell": "segpath_plasma"}


class SegPathProbe:
    """SegPath の 1 つの課題（``pathssl-patch segpath-mini`` の出力）を途中で回せる小ささにしたもの．

    流れは本番（``pathssl.patch.segpath.evaluate``）と同じ: teacher の backbone のパッチトークン → 学習用の固定した画素の特徴
    （双線形補間）→ 標準化 → 画素ごとのロジスティック回帰（2 クラス，重みなし．C の小さい順に前の解から）→ 検証用の全画素の Dice で
    C を選ぶ（同じなら小さい方）→ 評価用の全画素をまとめた Dice．本番と違うのは，元の画像の数（ファイルを作るときに選んだ数），
    C の候補（``segpath_c``）と L-BFGS の反復の上限（``segpath_max_iter``）．

    記録は ``probe_extra/<名前>/dice``（評価用），``probe_extra/<名前>/val_dice``（選んだ C の検証用），``probe_extra/<名前>/log10_c``．
    """

    def __init__(self, path: Path, device: torch.device, name: str | None = "segpath_smooth",
                 c: float | Sequence[float] = (1e-3, 5.2e-2, 1.93), batch: int = 64, max_iter: int = 300,
                 mmap: bool = False):
        """``name`` が None なら，ファイルの課題（``task``）から ``SEGPATH_NAMES`` の名前を引く．``mmap`` なら画像を
        ファイルの写像のまま持つ（pin しない．同じ計算機の学習のプロセスがページキャッシュの 1 つを共有する．値は変わらない）．"""
        d = torch.load(path, map_location="cpu", weights_only=False, mmap=mmap)
        if name is None:
            task = d.get("task")
            if task not in SEGPATH_NAMES:
                raise ValueError(f"{path}: 課題 {task!r} の記録の名前がない（{sorted(SEGPATH_NAMES)}）")
            name = SEGPATH_NAMES[task]
        self.images = d["images"]
        if torch.cuda.is_available() and not mmap:
            self.images = self.images.pin_memory()
        split = d["split"].long()
        self.idx = {k: torch.nonzero(split == v).squeeze(1) for k, v in (("train", 0), ("val", 1), ("test", 2))}
        if not all(len(v) for v in self.idx.values()):
            raise ValueError(f"{path}: 学習用，検証用，評価用のどれかが空")
        # 検証用と評価用のマスクは split が 1 と 2 の入力の並びのまま
        self.mask_bits = d["mask_bits"]
        vt = torch.nonzero(split > 0).squeeze(1)
        pos = torch.full((len(split),), -1, dtype=torch.long)
        pos[vt] = torch.arange(len(vt))
        self.mask_pos = pos
        self.yx = d["train_yx"].long().to(device)
        self.label = d["train_label"].long().to(device)
        self.size = self.images.shape[-1]
        cs = [c] if isinstance(c, (int, float)) else list(c)
        self.cs = sorted(float(x) for x in cs)
        self.name, self.device, self.batch, self.max_iter = name, device, batch, max_iter

    def _batches(self, split: str):
        idx = self.idx[split]
        for a in range(0, len(idx), self.batch):
            yield a, idx[a:a + self.batch]

    def _patch(self, backbone, rows: Tensor) -> Tensor:
        x = self.images[rows].to(self.device, non_blocking=True)
        return encode(backbone, _normalize(x), kind=module_kind(backbone))["patch"].float()

    def _masks(self, rows: Tensor) -> Tensor:
        bits = self.mask_bits[self.mask_pos[rows]].numpy()
        m = np.unpackbits(bits, axis=-1)[..., :self.size].astype(bool)
        return torch.from_numpy(m).to(self.device)

    @torch.no_grad()
    def evaluate(self, backbone) -> dict[str, float]:
        from pathssl.patch import probe

        size, dev = self.size, self.device
        feats = []
        for a, rows in self._batches("train"):
            grid = probe.token_grid(self._patch(backbone, rows))
            f = probe.sample_pixels(grid, self.yx[a:a + len(rows)], size)
            feats.append(probe.to_half(f.reshape(-1, f.shape[-1]), f"{self.name} の学習の画素の特徴"))
        x = torch.cat(feats)
        y = self.label.reshape(-1)
        del feats
        std = probe.Standardizer.fit(x)
        heads, head = [], None
        for c in self.cs:
            head = probe.fit_logreg(x, y, 2, c, init=head, std=std, max_iter=self.max_iter)
            heads.append(head)
        del x
        W = torch.cat([h.weight for h in heads], 1)
        bias = torch.cat([h.bias for h in heads])
        Wf = W / std.std.view(-1, 1)
        bf = bias - (std.mean / std.std) @ W

        def dice_counts(split: str, w: Tensor, b: Tensor) -> Tensor:
            cnt = torch.zeros(w.shape[1], 3, dtype=torch.float64, device=dev)
            for _, rows in self._batches(split):
                logit = probe.token_grid(self._patch(backbone, rows) @ w + b)
                pred = F.interpolate(logit, size=(size, size), mode="bilinear", align_corners=False) >= 0
                g = self._masks(rows).unsqueeze(1)
                cnt[:, 0] += (pred & g).sum((0, 2, 3)).double()
                cnt[:, 1] += (pred & ~g).sum((0, 2, 3)).double()
                cnt[:, 2] += (~pred & g).sum((0, 2, 3)).double()
            return 2 * cnt[:, 0] / (2 * cnt[:, 0] + cnt[:, 1] + cnt[:, 2]).clamp_min(1)

        vd = dice_counts("val", Wf, bf).cpu().numpy()
        best = int(np.argmax(vd))
        td = float(dice_counts("test", Wf[:, best:best + 1], bf[best:best + 1])[0])
        p = f"probe_extra/{self.name}"
        return {f"{p}/dice": td, f"{p}/val_dice": float(vd[best]), f"{p}/log10_c": float(np.log10(self.cs[best]))}
