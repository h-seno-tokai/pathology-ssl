"""細胞核の種類の分類（輪郭と種類の付いた画像．凍結したパッチトークンにトークンごとの線形のヘッド）．

データ（``prepare``）:
- 画像（H×W の RGB）ごとに，核の表（CSV．外接する箱と種類）と輪郭（JSON．``nuc`` の下に核ごとの ``contour``（(x, y) の並び））．
  表の列の名前は設定の ``nuclei.columns`` で与える．輪郭は PIL の ``ImageDraw.polygon``（縁を含む）で塗る．
- 使う核: 種類が ``classes`` のどれかで，画像の端の帯の外にある核．帯は画像ごとに，箱が左の端（0）に接する核の箱の右端の最大を L，
  右の端（W-1）に接する核の箱の左端の最小を R とし（なければ 0 と W-1），上下も同じく T，B とする．
  L < 左端，右端 < R，T < 上端，下端 < B の核だけを使う（帯は種類のない核も含むすべての核から求める）．

学習（``run``．組ごと）:
- 切り出し: 画像 1 枚から，左上を 0〜W-S の一様な整数で ``n_crops`` 個取り，それぞれを 90 度の回転と反転の 8 通りにする．縮めない．
- 画素: 切り出し 1 枚ごとに，箱が切り出しに収まる使う核の輪郭の中の画素から ``n_pixels`` 個を抜き出す（足りなければ重複を許す）．
  正解はその核の種類，重みは学習用の核の数のクラスごとの逆数．切り出しと画素の乱数はモデルによらない．
- 特徴は ``probe.sample_pixels``，ヘッドは ``probe.fit_logreg``（多クラス）．C は学習用の症例を 4 組に分けた交差検証の
  核ごとの Macro-F1 の平均で選び（同じ値なら C の小さい方），学習用のすべてで学習し直す．

予測と指標:
- 核ごとに，重心を中心にした S×S を切り出し（画像からはみ出すときは内側にずらす），輪郭の中の画素の softmax の平均が最大のクラス．
- 組ごとに Accuracy と Macro-F1．画素の Dice はクラスごとに，評価用の使う核の輪郭の中の画素（その核の切り出しで予測した値）の
  logit の最大のクラスと核の種類から，組の全画素をまとめて求める．
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

from pathssl.patch import probe

COLUMNS = {"case": "case", "image": "image", "nucleus": "nucleus", "type": "type",
           "left": "left", "right": "right", "top": "top", "bottom": "bottom"}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------- データ

def fill_contour(contour: Sequence[Sequence[float]], h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """輪郭 ((x, y) の並び) の中の画素（縁を含む）の (行, 列)．"""
    im = Image.new("1", (w, h))
    ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in contour], fill=1, outline=1)
    rr, cc = np.nonzero(np.asarray(im))
    return rr, cc


def usable(table: pd.DataFrame, classes: Sequence[str], w: int, h: int) -> np.ndarray:
    """使う核の印（表の行ごと）．表は 1 枚の画像のすべての核（列 left，right，top，bottom，type）．"""
    def edge(touch, col, fn, default):
        v = table.loc[touch, col]
        return fn(v) if len(v) else default

    L = edge(table.left <= 0, "right", np.max, 0)
    R = edge(table.right >= w - 1, "left", np.min, w - 1)
    T = edge(table.top <= 0, "bottom", np.max, 0)
    B = edge(table.bottom >= h - 1, "top", np.min, h - 1)
    inside = (L < table.left) & (table.right < R) & (T < table.top) & (table.bottom < B)
    return (inside & table.type.isin(list(classes))).to_numpy()


def prepare(table_csv: Path, json_dir: Path, image_dir: Path, classes: Sequence[str], columns: dict | None = None,
            json_suffix: str = "", image_suffix: str = ".tif", log: Callable[[str], None] = print) -> dict:
    """種類の付いた画像と使う核をまとめる（``run`` の入力）．"""
    cols = {**COLUMNS, **(columns or {})}
    t = pd.read_csv(table_csv).rename(columns={v: k for k, v in cols.items()})
    images = sorted(t.loc[t.type.isin(list(classes)), "image"].unique())
    imgs, cases, rows, pix = [], [], [], []
    for ii, name in enumerate(images):
        img = np.asarray(Image.open(image_dir / f"{name}{image_suffix}").convert("RGB"))
        h, w = img.shape[:2]
        g = t[t.image == name]
        use = usable(g, classes, w, h)
        nuc = json.loads((json_dir / f"{name}{json_suffix}.json").read_text())["nuc"]
        nuc = {int(k): (json.loads(v) if isinstance(v, str) else v) for k, v in nuc.items()}
        case = g.case.iloc[0]
        for r in g[use].itertuples():
            v = nuc[int(r.nucleus)]
            cont = json.loads(v["contour"]) if isinstance(v["contour"], str) else v["contour"]
            rr, cc = fill_contour(cont, h, w)
            # 塗った画素の外接する箱が表と一致することで，輪郭の向きの取り違えを防ぐ
            if (cc.min(), cc.max(), rr.min(), rr.max()) != (r.left, r.right, r.top, r.bottom):
                raise ValueError(f"{name} の核 {r.nucleus}: 輪郭を塗った箱が表と一致しない")
            rows.append({"image": ii, "nucleus": int(r.nucleus), "case": case, "label": list(classes).index(r.type),
                         "cy": float(rr.mean()), "cx": float(cc.mean()), "left": int(r.left), "right": int(r.right),
                         "top": int(r.top), "bottom": int(r.bottom)})
            pix.append(np.stack([rr, cc], 1).astype(np.int16))
        imgs.append(img)
        cases.append(case)
    nuclei = pd.DataFrame(rows)
    off = np.concatenate([[0], np.cumsum([len(p) for p in pix])]).astype(np.int64)
    counts = nuclei.label.value_counts().sort_index()
    log(f"{len(images)} 枚，{nuclei.case.nunique()} 症例，使う核 {len(nuclei)}（"
        + "，".join(f"{classes[k]} {v}" for k, v in counts.items()) + "）")
    return {"classes": list(classes), "images": np.stack(imgs), "image_names": images, "image_case": cases,
            "nuclei": nuclei.to_dict("list"), "pix_off": off, "pix": np.concatenate(pix)}


# ---------------------------------------------------------------------------- 切り出しと画素

def dihedral(x: torch.Tensor, t: int) -> torch.Tensor:
    """最後の 2 軸に，反転（t >= 4）の後に 90 度の回転を t % 4 回かける．"""
    if t >= 4:
        x = x.flip(-1)
    return torch.rot90(x, t % 4, dims=(-2, -1))


def dihedral_positions(size: int) -> np.ndarray:
    """(8, size*size): 変換 t の後に，元の画素 p（行が先の番号）が来る位置の番号．"""
    idx = torch.arange(size * size).view(size, size)
    out = np.empty((8, size * size), dtype=np.int64)
    for t in range(8):
        flat = dihedral(idx, t).reshape(-1).numpy()
        out[t, flat] = np.arange(size * size)
    return out


def train_plan(data: dict, size: int = 224, n_crops: int = 32, n_pixels: int = 64, seed: int = 0) -> dict:
    """学習用の切り出しと画素（モデルによらない）．画素の位置は変換の後の切り出しの中の (行, 列)．"""
    nuc = pd.DataFrame(data["nuclei"])
    h, w = data["images"].shape[1:3]
    off, pix = data["pix_off"], data["pix"]
    pos = dihedral_positions(size)
    rng = np.random.default_rng(seed)
    img, y0s, x0s, ts, yx, lab, nid = [], [], [], [], [], [], []
    by_image = {i: g for i, g in nuc.groupby("image")}
    for ii in range(len(data["images"])):
        g = by_image.get(ii)
        ys = rng.integers(0, h - size + 1, n_crops)
        xs = rng.integers(0, w - size + 1, n_crops)
        for y0, x0 in zip(ys, xs):
            inside = g[(g.left >= x0) & (g.right <= x0 + size - 1) & (g.top >= y0) & (g.bottom <= y0 + size - 1)] \
                if g is not None else g
            if inside is None or not len(inside):
                continue
            pool = np.concatenate([pix[off[j]:off[j + 1]] for j in inside.index])
            owner = np.concatenate([np.full(off[j + 1] - off[j], j) for j in inside.index])
            for t in range(8):
                k = rng.choice(len(pool), n_pixels, replace=len(pool) < n_pixels)
                p = (pool[k, 0].astype(np.int64) - y0) * size + (pool[k, 1].astype(np.int64) - x0)
                q = pos[t, p]
                img.append(ii), y0s.append(y0), x0s.append(x0), ts.append(t)
                yx.append(np.stack([q // size, q % size], 1))
                nid.append(owner[k])
                lab.append(nuc.label.to_numpy()[owner[k]])
    return {"image": np.asarray(img), "y0": np.asarray(y0s), "x0": np.asarray(x0s), "t": np.asarray(ts),
            "yx": np.stack(yx).astype(np.int64), "label": np.stack(lab), "nucleus": np.stack(nid)}


def eval_plan(data: dict, size: int = 224) -> dict:
    """核ごとの予測の切り出し（重心を中心に，画像の内側にずらす）．"""
    nuc = pd.DataFrame(data["nuclei"])
    h, w = data["images"].shape[1:3]
    y0 = np.clip(np.round(nuc.cy.to_numpy()).astype(int) - size // 2, 0, h - size)
    x0 = np.clip(np.round(nuc.cx.to_numpy()).astype(int) - size // 2, 0, w - size)
    return {"image": nuc.image.to_numpy(), "y0": y0, "x0": x0}


# ---------------------------------------------------------------------------- 特徴

@torch.no_grad()
def _crops(images: torch.Tensor, img: np.ndarray, y0: np.ndarray, x0: np.ndarray, t: np.ndarray | None,
           size: int) -> torch.Tensor:
    mean = torch.tensor(MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=images.device).view(1, 3, 1, 1)
    out = []
    for i in range(len(img)):
        c = images[img[i], :, y0[i]:y0[i] + size, x0[i]:x0[i] + size]
        out.append(dihedral(c, int(t[i])) if t is not None else c)
    return (torch.stack(out).float() / 255.0 - mean) / std


@torch.no_grad()
def train_features(encoder, tag, data: dict, plan: dict, device: torch.device, size: int = 224,
                   batch: int = 64) -> torch.Tensor:
    """学習用の画素の特徴 (切り出しの数 × 画素の数, D)（float16，CPU）．"""
    images = torch.from_numpy(data["images"]).permute(0, 3, 1, 2).contiguous().to(device)
    feats = []
    for b, i in enumerate(range(0, len(plan["image"]), batch)):
        s = slice(i, i + batch)
        x = _crops(images, plan["image"][s], plan["y0"][s], plan["x0"][s], plan["t"][s], size)
        grid = probe.token_grid(encoder(x, tag, b)["patch"])
        f = probe.sample_pixels(grid, torch.from_numpy(plan["yx"][s]).to(device), size)
        feats.append(f.reshape(-1, f.shape[-1]).half().cpu())
    return torch.cat(feats)


@torch.no_grad()
def eval_features(encoder, tag, data: dict, plan: dict, device: torch.device, size: int = 224,
                  batch: int = 64) -> torch.Tensor:
    """核ごとの切り出しでの，その核の輪郭の中の画素の特徴（核の順に並べる．float16，CPU）．"""
    images = torch.from_numpy(data["images"]).permute(0, 3, 1, 2).contiguous().to(device)
    off, pix = data["pix_off"], data["pix"]
    n = len(plan["image"])
    feats = []
    for b, i in enumerate(range(0, n, batch)):
        j = np.arange(i, min(i + batch, n))
        x = _crops(images, plan["image"][j], plan["y0"][j], plan["x0"][j], None, size)
        grid = probe.token_grid(encoder(x, tag, b)["patch"])
        cnt = off[j + 1] - off[j]
        yx = np.zeros((len(j), cnt.max(), 2), dtype=np.int64)
        for a, jj in enumerate(j):
            p = pix[off[jj]:off[jj + 1]].astype(np.int64) - np.array([plan["y0"][jj], plan["x0"][jj]])
            if p.min() < 0 or p.max() >= size:
                raise ValueError(f"核 {jj} の輪郭が切り出しに収まらない")
            yx[a, :len(p)] = p
        f = probe.sample_pixels(grid, torch.from_numpy(yx).to(device), size)
        for a in range(len(j)):
            feats.append(f[a, :cnt[a]].half().cpu())
    return torch.cat(feats)


# ---------------------------------------------------------------------------- 学習と評価

def macro_f1(y: np.ndarray, pred: np.ndarray, k: int) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(y, pred, labels=list(range(k)), average="macro", zero_division=0))


def class_weights(labels: np.ndarray, k: int) -> np.ndarray:
    """核の数のクラスごとの逆数．"""
    n = np.bincount(labels, minlength=k).astype(float)
    return np.where(n > 0, 1.0 / np.maximum(n, 1), 0.0)


def inner_groups(cases: Sequence[str], n: int, seed: int) -> list[list[str]]:
    """症例を n 組に分ける（並べ替えた症例を乱数で混ぜて順に配る）．"""
    cs = sorted(cases)
    order = np.random.default_rng(seed).permutation(len(cs))
    return [[cs[i] for i in order[g::n]] for g in range(n)]


class Fitter:
    """1 つのモデルの特徴（GPU に置く）で，症例の集合を指定してヘッドを学習し，核を予測する．"""

    def __init__(self, data: dict, plan: dict, ftrain: torch.Tensor, feval: torch.Tensor, device: torch.device):
        self.k = len(data["classes"])
        nuc = pd.DataFrame(data["nuclei"])
        self.nuc_case = nuc.case.to_numpy()
        self.nuc_label = nuc.label.to_numpy()
        npix = plan["label"].shape[1]
        self.pix_nuc = torch.from_numpy(plan["nucleus"].reshape(-1)).to(device)
        self.pix_label = torch.from_numpy(plan["label"].reshape(-1)).to(device)
        self.ftrain = ftrain.to(device)
        self.feval = feval.to(device)
        off = data["pix_off"]
        self.eval_nuc = torch.from_numpy(np.repeat(np.arange(len(off) - 1), np.diff(off))).to(device)
        self.eval_label = torch.from_numpy(self.nuc_label).to(device)[self.eval_nuc]
        self.device = device
        assert len(self.ftrain) == len(self.pix_nuc) == len(plan["label"]) * npix

    def train_rows(self, cases: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """その症例の学習用の画素の番号と重み．"""
        keep = torch.from_numpy(np.isin(self.nuc_case, list(cases))).to(self.device)
        rows = torch.nonzero(keep[self.pix_nuc]).squeeze(1)
        nuc_mask = np.isin(self.nuc_case, list(cases))
        cw = torch.from_numpy(class_weights(self.nuc_label[nuc_mask], self.k)).float().to(self.device)
        return rows, cw[self.pix_label[rows]]

    def fit(self, cases: Sequence[str], cs: Sequence[float], max_iter: int = 1000) -> list[tuple]:
        """C の候補ごとに (標準化，ヘッド)（C の小さい順に前の解から始める）．"""
        rows, w = self.train_rows(cases)
        x = self.ftrain[rows]
        std = probe.Standardizer.fit(x)
        y = self.pix_label[rows]
        out, head = [], None
        for c in sorted(cs):
            head = probe.fit_logreg(x, y, self.k, c, w=w, init=head, std=std, max_iter=max_iter)
            out.append((c, std, head))
        del x
        return out

    def predict_nuclei(self, std, head, nuclei: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """核ごとの確率 (n, K)（softmax の平均）と，画素ごとの予測と正解（その核の画素の並び）．"""
        sel = torch.from_numpy(nuclei).to(self.device)
        m = torch.zeros(len(self.nuc_label), dtype=torch.bool, device=self.device)
        m[sel] = True
        rows = torch.nonzero(m[self.eval_nuc]).squeeze(1)
        logit = probe.predict(head, std, self.feval[rows])
        prob = logit.softmax(1)
        acc = torch.zeros(len(self.nuc_label), self.k, device=self.device)
        acc.index_add_(0, self.eval_nuc[rows], prob)
        cnt = torch.bincount(self.eval_nuc[rows], minlength=len(self.nuc_label)).clamp_min(1)
        p = (acc / cnt.unsqueeze(1))[sel]
        return p.cpu().numpy(), logit.argmax(1).cpu().numpy(), self.eval_label[rows].cpu().numpy()


def pixel_dice(pred: np.ndarray, gt: np.ndarray, k: int) -> np.ndarray:
    return np.array([probe.dice(pred == c, gt == c) for c in range(k)])


def run(data: dict, plan: dict, ftrain: torch.Tensor, feval: torch.Tensor, folds: Sequence[Sequence[str]],
        device: torch.device, cs: Sequence[float], inner: int = 4, seed: int = 0, max_iter: int = 1000,
        log: Callable[[str], None] = print) -> dict:
    """組ごとの交差検証．"""
    fit = Fitter(data, plan, ftrain, feval, device)
    k, classes = fit.k, data["classes"]
    nuc = pd.DataFrame(data["nuclei"])
    all_cases = sorted(set(nuc.case))
    fold_rows, nuc_rows, inner_rows = [], [], []
    for fi, test_cases in enumerate(folds, 1):
        test_cases = list(test_cases)
        train_cases = [c for c in all_cases if c not in test_cases]
        if set(train_cases) & set(test_cases):
            raise AssertionError("学習用と評価用の症例が重なる")
        groups = inner_groups(train_cases, inner, seed * 1000 + fi)
        scores = np.zeros((inner, len(cs)))
        for gi, val in enumerate(groups):
            tr = [c for c in train_cases if c not in val]
            val_idx = np.nonzero(np.isin(nuc.case.to_numpy(), val))[0]
            for ci, (c, std, head) in enumerate(fit.fit(tr, cs, max_iter)):
                p, _, _ = fit.predict_nuclei(std, head, val_idx)
                scores[gi, ci] = macro_f1(fit.nuc_label[val_idx], p.argmax(1), k)
                inner_rows.append({"fold": fi, "inner": gi + 1, "C": c, "macro_f1": scores[gi, ci]})
        mean = scores.mean(0)
        best = int(np.argmax(mean))  # 同じ値なら前（C の小さい方）
        c_best = sorted(cs)[best]
        (_, std, head), = fit.fit(train_cases, [c_best], max_iter)
        test_idx = np.nonzero(np.isin(nuc.case.to_numpy(), test_cases))[0]
        p, pp, pg = fit.predict_nuclei(std, head, test_idx)
        pred = p.argmax(1)
        y = fit.nuc_label[test_idx]
        d = pixel_dice(pp, pg, k)
        row = {"fold": fi, "n": len(test_idx), "C": c_best, "inner_macro_f1": float(mean[best]),
               "accuracy": float((pred == y).mean()), "macro_f1": macro_f1(y, pred, k),
               **{f"dice_{classes[c]}": d[c] for c in range(k)}, "dice_mean": float(np.nanmean(d)),
               "n_train_pixels": int(len(fit.train_rows(train_cases)[0]))}
        fold_rows.append(row)
        log(f"組 {fi}: 核 {len(test_idx)}，C {c_best:g}，Accuracy {row['accuracy']:.3f}，Macro-F1 {row['macro_f1']:.3f}，"
            f"Dice {row['dice_mean']:.3f}")
        for a, j in enumerate(test_idx):
            r = nuc.iloc[j]
            nuc_rows.append({"image": data["image_names"][int(r.image)], "nucleus": int(r.nucleus), "case": r.case,
                             "fold": fi, "label": classes[int(r.label)], "pred": classes[int(pred[a])],
                             **{f"p_{classes[c]}": float(p[a, c]) for c in range(k)},
                             "n_pixels": int(data["pix_off"][j + 1] - data["pix_off"][j])})
    folds_df = pd.DataFrame(fold_rows)
    nuc_df = pd.DataFrame(nuc_rows)
    conf = pd.crosstab(pd.Categorical(nuc_df.label, classes), pd.Categorical(nuc_df.pred, classes), dropna=False)
    return {"folds": folds_df, "nuclei": nuc_df, "confusion": conf, "inner": pd.DataFrame(inner_rows)}


def summarize_folds(folds: pd.DataFrame) -> dict:
    """5 組の平均と標準偏差（不偏）．"""
    out = {}
    for col in folds.columns:
        if col in ("fold", "n", "C", "n_train_pixels"):
            continue
        out[f"{col}_mean"] = float(folds[col].mean())
        out[f"{col}_sd"] = float(folds[col].std(ddof=1))
    return out
