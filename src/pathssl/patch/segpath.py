"""SegPath（H&E の画像の画素ごとの 2 クラス分類．8 種類の組織と細胞）による評価．

切り分け（``cut``．CPU）:
- 課題ごとに，公式の分割（``<抗体>_fileinfo.csv`` の ``train_val_test``）の学習用と検証用から，元の画像（984×984）を単位に
  ``n_train`` 枚と ``n_val`` 枚を固定した乱数で選ぶ．評価用はすべて．
- 圧縮ファイル（tar.gz）を先頭から流して読み，選んだ画像の ``_HE.png`` と ``_mask.png`` だけを取り出す．
- 中央の 768×768（左上 (108, 108)）を 256×256 の 3×3 枚に分け，画像は双三次補間で 224×224 にして PNG（ICC プロファイルなし），
  マスクは最近傍で 224×224 にして 1 ビットの PNG．名前は ``<元の名前>_<行><列>_HE.png`` と ``_mask.png``．
- ``index.csv``: 切り分けた 1 枚ごとに名前，元の画像，スライド，分割，行，列．

評価（``evaluate``．モデルと課題ごと）:
- 学習の画素: 学習用の入力 1 枚ごとに，224×224 の画素から ``n_pixels`` 個を一様に抜き出す（入力の名前から決まる乱数．モデルによらない）．
  正解はマスクの値．特徴は ``probe.sample_pixels``，ヘッドは ``probe.fit_logreg``（2 クラス．重みなし）．
- 予測: トークンごとの logit を双線形補間（角を合わせない）で 224×224 に広げ，0 以上（シグモイドが 0.5 以上）を陽性．
- C は検証用の全画素をまとめた Dice で選ぶ（同じ値なら C の小さい方）．
- 評価用の入力ごとに，陽性の画素の TP，FP，FN，TN を記録する（``tiles.csv``）．値と区間は ``summarize`` で求める．

上限の目安（``bound``）: マスクからトークンの受け持つ範囲（224/n 画素の四方）の陽性の割合を求め，同じように広げて 0.5 以上を陽性．

指標（``summarize``）:
- 全画素をまとめた Dice: 2ΣTP / (2ΣTP + ΣFP + ΣFN)．
- THUNDER と同じ画像ごとの値: 入力ごとに，正解と予測に現れるクラス（背景と陽性）の F1 の平均（scikit-learn の
  ``f1_score(average="macro")``．両方とも背景だけなら 1）を，画素の数 × 重みで平均する．重みは，正解に陽性がある入力は
  max(1, 陽性のない入力の割合 × 16)，陽性のない入力は 1．あわせて陽性の Dice だけの同じ重みの平均も出す．
- 区間: 評価用の入力をスライドを単位に ``n_boot`` 回選び直すブートストラップ（numpy の ``default_rng(seed)``）．
  課題の平均は，同じ回の課題ごとの値の平均．2 つのモデルの差は同じ選び直しで求める．
"""

from __future__ import annotations

import io
import multiprocessing
import subprocess
import tarfile
import zlib
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from pathssl.patch import probe

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
NO_BG_ONLY_WEIGHT = 16.0  # THUNDER の no_bg_only_weight_test


# ---------------------------------------------------------------------------- 切り分け

def parse_name(base: str) -> tuple[str, str]:
    """``<抗体>_<種類>_<スライド>_<x>_<y>`` から (スライド, 元の名前)．"""
    head, slide, _, _ = base.rsplit("_", 3)
    return f"{head}_{slide}", base


def select_images(fileinfo: Path, n_train: int, n_val: int, seed: int) -> pd.DataFrame:
    """使う元の画像（列 image，split）．乱数は課題の名前から決める．"""
    t = pd.read_csv(fileinfo)
    t = t[t.filename.str.endswith("_mask.png")].copy()
    t["image"] = t.filename.map(lambda f: Path(f).name[:-len("_mask.png")])
    t = t.sort_values("image").reset_index(drop=True)
    rng = np.random.default_rng([seed, zlib.crc32(fileinfo.name.encode())])
    out = []
    for split, n in (("train", n_train), ("val", n_val), ("test", None)):
        g = t[t.train_val_test == split]
        if n is not None and len(g) > n:
            g = g.iloc[np.sort(rng.choice(len(g), n, replace=False))]
        out.append(pd.DataFrame({"image": g.image, "split": split}))
    return pd.concat(out, ignore_index=True)


def cut_pair(he: bytes, mask: bytes, base: str, out_dir: Path, crop: int = 768, tile: int = 256,
             size: int = 224) -> list[str]:
    """1 組の画像とマスクを切り分けて保存し，入力の名前を返す．"""
    a = Image.open(io.BytesIO(he)).convert("RGB")
    m = np.asarray(Image.open(io.BytesIO(mask)))
    if m.ndim == 3:
        m = m[..., 0]
    h, w = m.shape
    if (a.height, a.width) != (h, w):
        raise ValueError(f"{base}: 画像とマスクの大きさが違う")
    y0, x0 = (h - crop) // 2, (w - crop) // 2
    names = []
    for r in range(crop // tile):
        for c in range(crop // tile):
            ys, xs = y0 + r * tile, x0 + c * tile
            name = f"{base}_{r}{c}"
            im = a.crop((xs, ys, xs + tile, ys + tile)).resize((size, size), Image.BICUBIC)
            im.save(out_dir / f"{name}_HE.png", icc_profile=None)
            mk = Image.fromarray((m[ys:ys + tile, xs:xs + tile] > 0).astype(np.uint8) * 255).resize((size, size),
                                                                                                    Image.NEAREST)
            mk.convert("1", dither=Image.Dither.NONE).save(out_dir / f"{name}_mask.png")
            names.append(name)
    return names


def cut(archive: Path, fileinfo: Path, out_dir: Path, n_train: int, n_val: int, seed: int, workers: int = 8,
        log: Callable[[str], None] = print) -> pd.DataFrame:
    """1 つの課題の圧縮ファイルから，選んだ画像を切り分ける．"""
    sel = select_images(fileinfo, n_train, n_val, seed)
    want = dict(zip(sel.image, sel.split))
    for s in ("train", "val", "test"):
        (out_dir / s).mkdir(parents=True, exist_ok=True)
    pending: dict[str, dict[str, bytes]] = {}
    futures, rows = [], []
    proc = subprocess.Popen(["gzip", "-dc", str(archive)], stdout=subprocess.PIPE, bufsize=1 << 24)
    seen = 0
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx) as ex, tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
        for mem in tar:
            if not mem.isfile():
                continue
            fn = Path(mem.name).name
            if fn.endswith("_HE.png"):
                base, kind = fn[:-len("_HE.png")], "he"
            elif fn.endswith("_mask.png"):
                base, kind = fn[:-len("_mask.png")], "mask"
            else:
                continue
            if base not in want:
                continue
            pending.setdefault(base, {})[kind] = tar.extractfile(mem).read()
            if len(pending[base]) == 2:
                d = pending.pop(base)
                split = want[base]
                futures.append((base, split, ex.submit(cut_pair, d["he"], d["mask"], base, out_dir / split)))
                seen += 1
                if seen % 500 == 0:
                    log(f"{archive.name}: {seen}/{len(want)}")
            if len(futures) > 4 * workers:
                for base_, split_, f in futures:
                    rows += [(n, base_, parse_name(base_)[0], split_) for n in f.result()]
                futures = []
        for base_, split_, f in futures:
            rows += [(n, base_, parse_name(base_)[0], split_) for n in f.result()]
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"{archive}: gzip が {proc.returncode} で終わった")
    missing = set(want) - {r[1] for r in rows}
    if missing:
        raise RuntimeError(f"{archive}: 選んだ画像のうち {len(missing)} 枚が見つからない（例 {sorted(missing)[:3]}）")
    idx = pd.DataFrame(rows, columns=["name", "image", "slide", "split"])
    idx["row"] = idx.name.str[-2].astype(int)
    idx["col"] = idx.name.str[-1].astype(int)
    idx = idx.sort_values(["split", "name"]).reset_index(drop=True)
    idx.to_csv(out_dir / "index.csv", index=False)
    log(f"{archive.name}: " + "，".join(f"{s} {int((idx.split == s).sum())}" for s in ("train", "val", "test")))
    return idx


# ---------------------------------------------------------------------------- 読み込み

class Tiles(Dataset):
    def __init__(self, root: Path, index: pd.DataFrame, n_pixels: int = 0, seed: int = 0):
        self.root, self.n_pixels, self.seed = root, n_pixels, seed
        self.names = index.name.tolist()
        self.splits = index.split.tolist()

    def __len__(self) -> int:
        return len(self.names)

    def pixels(self, i: int, size: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, zlib.crc32(self.names[i].encode())])
        p = rng.choice(size * size, self.n_pixels, replace=False)
        return np.stack([p // size, p % size], 1)

    def __getitem__(self, i: int):
        d = self.root / self.splits[i]
        img = np.asarray(Image.open(d / f"{self.names[i]}_HE.png").convert("RGB"))
        mask = np.asarray(Image.open(d / f"{self.names[i]}_mask.png").convert("L")) > 0
        out = {"img": torch.from_numpy(img.copy()).permute(2, 0, 1), "mask": torch.from_numpy(mask.copy()), "i": i}
        if self.n_pixels:
            out["yx"] = torch.from_numpy(self.pixels(i, img.shape[0]))
        return out


def _loader(ds: Dataset, batch: int, workers: int) -> DataLoader:
    return DataLoader(ds, batch_size=batch, num_workers=workers, pin_memory=True, persistent_workers=False)


def _normalize(img: torch.Tensor) -> torch.Tensor:
    mean = img.new_tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = img.new_tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)
    return (img.float() / 255.0 - mean) / std


def counts(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """(B, ...) の予測と正解（bool）から，入力ごとの (TP, FP, FN, TN)（B, 4）．"""
    p, g = pred.flatten(1), gt.flatten(1)
    tp = (p & g).sum(1)
    fp = (p & ~g).sum(1)
    fn = (~p & g).sum(1)
    tn = (~p & ~g).sum(1)
    return torch.stack([tp, fp, fn, tn], 1)


def upsample_positive(logit: torch.Tensor, size: int) -> torch.Tensor:
    """トークンごとの logit (B, K, n, n) を size×size に広げて 0 以上を陽性に（B, K, size, size）．"""
    return F.interpolate(logit, size=(size, size), mode="bilinear", align_corners=False) >= 0


# ---------------------------------------------------------------------------- 評価

@torch.no_grad()
def evaluate(encoder, tag, root: Path, index: pd.DataFrame, device: torch.device, cs: Sequence[float],
             n_pixels: int = 64, seed: int = 0, batch: int = 64, workers: int = 6, max_iter: int = 1000,
             log: Callable[[str], None] = print) -> dict:
    """1 つのモデルと課題の評価．"""
    size = 224
    train = index[index.split == "train"].reset_index(drop=True)
    val = index[index.split == "val"].reset_index(drop=True)
    test = index[index.split == "test"].reset_index(drop=True)
    feats, labels = [], []
    for b, d in enumerate(_loader(Tiles(root, train, n_pixels, seed), batch, workers)):
        x = _normalize(d["img"].to(device, non_blocking=True))
        grid = probe.token_grid(encoder(x, tag, b)["patch"])
        yx = d["yx"].to(device)
        f = probe.sample_pixels(grid, yx, size)
        feats.append(probe.to_half(f.reshape(-1, f.shape[-1]), f"{tag.name} の学習の画素の特徴"))
        m = d["mask"].to(device)
        labels.append(m[torch.arange(len(m), device=device).view(-1, 1), yx[..., 0], yx[..., 1]].reshape(-1))
    x = torch.cat(feats)
    y = torch.cat(labels).long()
    del feats
    log(f"{tag.name}: 学習の画素 {tuple(x.shape)}，陽性の割合 {y.float().mean().item():.3f}")
    std = probe.Standardizer.fit(x)
    heads, head = [], None
    for c in sorted(cs):
        head = probe.fit_logreg(x, y, 2, c, init=head, std=std, max_iter=max_iter)
        heads.append(head)
    del x, y
    torch.cuda.empty_cache()
    # 全 C のヘッドを 1 つの線形にまとめる（標準化も重みに畳む: (f - m)/s @ W + b = f @ (W/s) + (b - (m/s) @ W)）
    W = torch.cat([h.weight for h in heads], 1)
    bias = torch.cat([h.bias for h in heads])
    Wf = W / std.std.view(-1, 1)
    bf = bias - (std.mean / std.std) @ W

    def token_logits(img: torch.Tensor, b: int, w: torch.Tensor, bb: torch.Tensor) -> torch.Tensor:
        patch = encoder(_normalize(img.to(device, non_blocking=True)), tag, b)["patch"]
        return probe.token_grid(patch @ w + bb)  # (B, K, n, n)

    vc = torch.zeros(len(cs), 4, dtype=torch.float64, device=device)
    for b, d in enumerate(_loader(Tiles(root, val), batch, workers)):
        pred = upsample_positive(token_logits(d["img"], b, Wf, bf), size)  # (B, C の数, size, size)
        g = d["mask"].to(device).unsqueeze(1)
        vc[:, 0] += (pred & g).sum((0, 2, 3)).double()
        vc[:, 1] += (pred & ~g).sum((0, 2, 3)).double()
        vc[:, 2] += (~pred & g).sum((0, 2, 3)).double()
    vd = (2 * vc[:, 0] / (2 * vc[:, 0] + vc[:, 1] + vc[:, 2]).clamp_min(1)).cpu().numpy()
    best = int(np.argmax(vd))
    c_best = sorted(cs)[best]
    rows = []
    for b, d in enumerate(_loader(Tiles(root, test), batch, workers)):
        pred = upsample_positive(token_logits(d["img"], b, Wf[:, best:best + 1], bf[best:best + 1]), size)[:, 0]
        rows.append(counts(pred, d["mask"].to(device)).cpu())
    cnt = torch.cat(rows).numpy()
    tiles = pd.DataFrame({"name": test.name, "slide": test.slide, "tp": cnt[:, 0], "fp": cnt[:, 1], "fn": cnt[:, 2],
                          "tn": cnt[:, 3]})
    return {"tiles": tiles, "C": c_best, "val_dice": dict(zip(sorted(cs), vd.tolist())),
            "n_train_tiles": len(train), "n_val_tiles": len(val)}


@torch.no_grad()
def bound(root: Path, index: pd.DataFrame, n: int, device: torch.device, batch: int = 256,
          workers: int = 6) -> pd.DataFrame:
    """上限の目安（トークンの格子 n×n）の評価用の入力ごとの (TP, FP, FN, TN)．"""
    test = index[index.split == "test"].reset_index(drop=True)
    size = 224
    rows = []
    for d in _loader(Tiles(root, test), batch, workers):
        m = d["mask"].to(device).float().unsqueeze(1)
        frac = F.adaptive_avg_pool2d(m, n)  # 受け持つ範囲（224/n 画素の四方）の陽性の割合
        pred = F.interpolate(frac, size=(size, size), mode="bilinear", align_corners=False)[:, 0] >= 0.5
        rows.append(counts(pred, d["mask"].to(device)).cpu())
    cnt = torch.cat(rows).numpy()
    return pd.DataFrame({"name": test.name, "slide": test.slide, "tp": cnt[:, 0], "fp": cnt[:, 1], "fn": cnt[:, 2],
                         "tn": cnt[:, 3]})


# ---------------------------------------------------------------------------- 学習の中の小さい組

def _stratified_images(g: pd.DataFrame, n: int, rng: np.random.Generator) -> list[str]:
    """元の画像（列 image，slide）から n 枚を，スライドごとの枚数に比例する数だけ選ぶ（n が全体以上ならすべて）．

    スライドの割り当ては n × (そのスライドの枚数 / 全体) の切り捨てに，n がスライドの数以上なら各 1 枚以上を保証し，
    足りない分は端数の大きい順（同じなら名前の順）に 1 枚ずつ足す．スライドの中は一様に選ぶ．
    """
    per = g.drop_duplicates("image").groupby("slide").image.apply(sorted).sort_index()
    total = int(per.map(len).sum())
    if n >= total:
        return sorted(i for imgs in per for i in imgs)
    cnt = per.map(len).to_numpy()
    want = n * cnt / total
    alloc = np.floor(want).astype(int)
    if n >= len(per):
        alloc = np.maximum(alloc, 1)
    while alloc.sum() > n:  # 1 枚以上の保証で超えた分は，割り当ての余りが最も大きいスライドから減らす
        j = int(np.argmax(np.where(alloc > 1, alloc - want, -np.inf)))
        alloc[j] -= 1
    while alloc.sum() < n:
        j = int(np.argmax(np.where(alloc < cnt, want - alloc, -np.inf)))
        alloc[j] += 1
    out = []
    for imgs, k in zip(per, alloc):
        out += [imgs[i] for i in np.sort(rng.choice(len(imgs), int(k), replace=False))]
    return sorted(out)


def build_mini(root: Path, index: pd.DataFrame, task: str, n_train: int, n_val: int, n_test: int,
               n_pixels: int = 64, seed: int = 0, workers: int = 8, log: Callable[[str], None] = print) -> dict:
    """学習の中で回す小さい組（``pathssl.train.label_probe.SegPathProbe``）を 1 つの辞書にまとめる．

    ``index``（``cut`` の出力）の分割ごとに，元の画像の単位で ``n_train``，``n_val``，``n_test`` 枚を，スライドごとの枚数に
    比例させて選ぶ（乱数は ``default_rng([seed, crc32(課題)])``）．選んだ元の画像の切り分けた入力（3×3 枚）をすべて使う．
    学習用の画素は本番の ``evaluate`` と同じ（``Tiles.pixels``．入力の名前から決まる）．

    返す辞書: images (N,3,S,S) uint8，split (N,) int8（0 学習，1 検証，2 評価．この順に並ぶ），name，image，slide（N 個のリスト），
    train_yx (学習の入力の数, n_pixels, 2) int16，train_label (同, n_pixels) uint8，
    mask_bits (検証と評価の入力の数, S, ⌈S/8⌉) uint8（``np.packbits`` を行ごとに．検証と評価の並びのまま），ほかに設定．
    """
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng([seed, zlib.crc32(task.encode())])
    parts, chosen = [], {}
    for code, (split, n) in enumerate((("train", n_train), ("val", n_val), ("test", n_test))):
        g = index[index.split == split]
        imgs = _stratified_images(g, int(n), rng)
        chosen[split] = imgs
        t = g[g.image.isin(set(imgs))].sort_values("name").reset_index(drop=True)
        t["code"] = code
        parts.append(t)
        log(f"{task} {split}: 元の画像 {len(imgs)}/{g.image.nunique()}，入力 {len(t)}，"
            f"スライド {t.slide.nunique()}/{g.slide.nunique()}")
    t = pd.concat(parts, ignore_index=True)
    ds = Tiles(root, t, n_pixels, seed)

    def load(i: int):
        d = ds[i]
        return d["img"].numpy(), d["mask"].numpy()

    with ThreadPoolExecutor(workers) as ex:
        loaded = list(ex.map(load, range(len(t))))
    images = np.stack([a for a, _ in loaded])
    masks = np.stack([m for _, m in loaded])
    s = images.shape[-1]
    tr = np.nonzero(t.code.to_numpy() == 0)[0]
    yx = np.stack([ds.pixels(int(i), s) for i in tr])
    label = masks[tr[:, None], yx[..., 0], yx[..., 1]]
    vt = np.nonzero(t.code.to_numpy() > 0)[0]
    log(f"{task}: 入力 {len(t)}（{images.nbytes / 2**30:.2f} GiB），学習の画素の陽性の割合 {label.mean():.3f}")
    return {"task": task, "images": torch.from_numpy(images), "split": torch.from_numpy(t.code.to_numpy().astype(np.int8)),
            "name": t.name.tolist(), "image": t.image.tolist(), "slide": t.slide.tolist(),
            "train_yx": torch.from_numpy(yx.astype(np.int16)), "train_label": torch.from_numpy(label.astype(np.uint8)),
            "mask_bits": torch.from_numpy(np.packbits(masks[vt], axis=-1)),
            "n_pixels": n_pixels, "seed": seed, "n_images": {k: len(v) for k, v in chosen.items()},
            "source": str(root)}


# ---------------------------------------------------------------------------- 指標

def pooled_dice(t: pd.DataFrame) -> float:
    tp, fp, fn = t.tp.sum(), t.fp.sum(), t.fn.sum()
    return float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else float("nan")


def thunder_weights(t: pd.DataFrame) -> np.ndarray:
    gt_pos = (t.tp + t.fn).to_numpy() > 0
    w = (t.tp + t.fp + t.fn + t.tn).to_numpy().astype(float)
    freq_bg_only = 1.0 - gt_pos.mean()
    w[gt_pos] *= max(1.0, freq_bg_only * NO_BG_ONLY_WEIGHT)
    return w


def per_image_scores(t: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """入力ごとの (背景と陽性の F1 の平均（現れるクラスだけ），陽性の Dice（正解も予測も空なら 1））．"""
    tp, fp, fn, tn = (t[k].to_numpy().astype(float) for k in ("tp", "fp", "fn", "tn"))
    pos_present = (tp + fp + fn) > 0      # 正解か予測に陽性がある
    neg_present = (tn + fp + fn) > 0      # 正解か予測に背景がある
    f_pos = np.where(pos_present, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 1.0)
    f_neg = np.where(neg_present, 2 * tn / np.maximum(2 * tn + fp + fn, 1), 1.0)
    macro = (np.where(pos_present, f_pos, 0) + np.where(neg_present, f_neg, 0)) / (
        pos_present.astype(float) + neg_present.astype(float))
    return macro, f_pos


def task_values(t: pd.DataFrame) -> dict:
    w = thunder_weights(t)
    macro, f_pos = per_image_scores(t)
    return {"dice_pooled": pooled_dice(t), "dice_thunder": float(np.average(macro, weights=w)),
            "dice_per_image_pos": float(np.average(f_pos, weights=w)), "n_tiles": len(t),
            "frac_bg_only": float(((t.tp + t.fn) == 0).mean())}


def boot_pooled(t: pd.DataFrame, n_boot: int, seed: int) -> np.ndarray:
    """スライドを単位に選び直した，全画素をまとめた Dice（n_boot,）．"""
    g = t.groupby("slide")[["tp", "fp", "fn"]].sum().sort_index()
    rng = np.random.default_rng(seed)
    k = len(g)
    draws = rng.multinomial(k, np.full(k, 1.0 / k), size=n_boot)  # (n_boot, スライド) の選ばれた回数
    s = draws @ g.to_numpy().astype(float)
    return 2 * s[:, 0] / np.maximum(2 * s[:, 0] + s[:, 1] + s[:, 2], 1)
