"""細胞核の種類の分類: 凍結した ViT の全ブロックの出力を，核の位置で読む小さな Transformer のヘッド．

特徴（``extract_layers``．モデルごとに 1 回）:
- 核ごとに，重心を中心にした S×S の切り出し（``nucleus_types.eval_plan``）を，90 度の回転と反転の 8 通りにして ViT に通す．
- 全ブロックの出力（正規化の前の残差の流れ）から，次の行を取り出す（1 行 = ブロックの数 × 次元）．
  - 先頭のトークン（CLS と register．``kind`` 0 が CLS，1〜R が register）．
  - 核の輪郭が覆うパッチトークン（``kind`` R+1）．トークンごとに，核に覆われる画素の割合（``cov``）と，
    トークンの中心から見た核の重心の位置（``dy``，``dx``．トークンの辺を 1 とする）を持つ．
- ``feats.npy``（行 × ブロック × 次元，float16）と ``meta.npz``（サンプルごとの行の範囲，核，変換）を書く．

ヘッド（``HeadNet``）:
- 入力の系列: 行 × ブロックのトークン（mode ``tokens``），またはブロックごとに核の範囲のトークンを覆う割合で平均した
  ブロックの数のトークン（mode ``pool``．先頭のトークンは使わない）．
- 各トークンをブロックごとの LayerNorm にかけ，共通の線形で次元を下げ，ブロック，種類（CLS，register，核の範囲），
  位置（dy，dx，cov の MLP）の埋め込みを足す．学習するベクトル 1 個を先頭に置いて Transformer に通し，その出力を MLP で 4 クラスに．
- 損失は核ごとの交差エントロピー（重みは学習用の核の数のクラスごとの逆数）．1 エポックは学習用の核の 8 通りの変換すべて．

学習と評価（``run``）:
- 組ごとに，学習用の症例を 4 組に分けた交差検証で，エポックごとの検証用の Macro-F1（8 通りの変換の softmax の平均）の
  4 組の平均が最大のエポックを選ぶ．学習用のすべてで同じ学習率の予定のまま学習し，そのエポックで止めて評価用を予測する．
- 評価用の核の予測は，変換なし（view 0）と 8 通りの平均（TTA）の 2 通り．
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pathssl.amp import amp_dtype, autocast, check_finite
from pathssl.eval.encoders import encode
from pathssl.patch import nucleus_types as N

VIEWS = 8


# ---------------------------------------------------------------------------- 特徴

def footprints(data: dict, plan: dict, size: int, grid: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """サンプル（核 × 変換．核が先）ごとに，覆うトークンの番号と (dy, dx, cov)（T, 3）．"""
    tok = size // grid
    pos = N.dihedral_positions(size)
    off, pix = data["pix_off"], data["pix"]
    out = []
    for j in range(len(off) - 1):
        p = pix[off[j]:off[j + 1]].astype(np.int64) - np.array([plan["y0"][j], plan["x0"][j]])
        flat = p[:, 0] * size + p[:, 1]
        for t in range(VIEWS):
            q = pos[t, flat]
            y, x = q // size, q % size
            k = (y // tok) * grid + (x // tok)
            ids, cnt = np.unique(k, return_counts=True)
            cy, cx = y.mean(), x.mean()
            ty, tx = ids // grid, ids % grid
            geo = np.stack([(cy - (ty + 0.5) * tok) / tok, (cx - (tx + 0.5) * tok) / tok, cnt / tok ** 2], 1)
            out.append((ids, geo.astype(np.float32)))
    return out


def _layer_source(encoder, tag) -> tuple[int, int, int, int, Callable[[Tensor, int], Tensor], Callable[[], None]]:
    """(ブロックの数，先頭のトークンの数，パッチの 1 辺の画素，次元，全ブロックの出力 (B, L, トークン, D) を返す関数，後片付け)．"""
    if encoder.kind == "vit":
        vit = encoder.module
        sp = vit.spec
        if sp.recurrent is not None:
            raise ValueError("Recurrent Depth のモデルには使えない")
        L = sp.depth

        def run(x: Tensor, b: int) -> Tensor:
            out = encode(vit, x, layers=list(range(L)))
            h = torch.stack(out["layers"], 1)
            check_finite(h, f"{encoder.name} の全ブロックの出力")
            return h.float()

        return L, sp.n_prefix, sp.patch, sp.width, run, lambda: None
    model = encoder.module.model
    blocks = list(model.blocks)
    captured: list[Tensor] = []
    hooks = [blk.register_forward_hook(lambda m, i, o: captured.append(o)) for blk in blocks]

    def run(x: Tensor, b: int) -> Tensor:
        captured.clear()
        encoder(x, tag, b)
        return torch.stack(captured, 1).float()

    def close() -> None:
        for hk in hooks:
            hk.remove()

    return len(blocks), 1 + encoder.module.registers, int(model.patch_embed.patch_size[0]), model.embed_dim, run, close


@torch.no_grad()
def extract_layers(encoder, tag, data: dict, out_dir: Path, device: torch.device, size: int = 224, batch: int = 32,
                   log: Callable[[str], None] = print) -> None:
    """全ブロックの出力の行を ``out_dir`` に書く（timm の ViT と本研究の ViT）．

    トークンの格子は入力の切り出し（``size``）をパッチの 1 辺で割った数（モデルの構成の画像の大きさではない）．
    出力のトークンの数が先頭のトークンと格子の数の和でなければ止める．
    """
    L, n_prefix, patch, D, run_layers, close = _layer_source(encoder, tag)
    if size % patch:
        close()
        raise ValueError(f"切り出しの 1 辺 {size} がパッチの 1 辺 {patch} で割り切れない")
    grid = size // patch
    plan = N.eval_plan(data, size)
    fps = footprints(data, plan, size, grid)
    n_rows = np.array([n_prefix + len(ids) for ids, _ in fps])
    sample_off = np.concatenate([[0], np.cumsum(n_rows)]).astype(np.int64)
    R = int(sample_off[-1])
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"{tag.name}: サンプル {len(fps)}，行 {R}，ブロック {L}，次元 {D}，{R * L * D * 2 / 1e9:.1f} GB")
    feats = np.lib.format.open_memmap(out_dir / "feats.tmp.npy", mode="w+", dtype=np.float16, shape=(R, L, D))
    kind = np.zeros(R, np.int8)
    geo = np.zeros((R, 3), np.float32)
    for s, (ids, g) in enumerate(fps):
        a = sample_off[s]
        kind[a:a + n_prefix] = np.arange(n_prefix)
        kind[a + n_prefix:sample_off[s + 1]] = n_prefix
        geo[a + n_prefix:sample_off[s + 1]] = g
    images = torch.from_numpy(data["images"]).permute(0, 3, 1, 2).contiguous().to(device)
    mean = torch.tensor(N.MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(N.STD, device=device).view(1, 3, 1, 1)
    n_samples = len(fps)
    vmax = 0.0
    t0 = time.time()
    try:
        for bi, i in enumerate(range(0, n_samples, batch)):
            ss = np.arange(i, min(i + batch, n_samples))
            crops = []
            for s in ss:
                j, t = divmod(int(s), VIEWS)
                c = images[plan["image"][j], :, plan["y0"][j]:plan["y0"][j] + size, plan["x0"][j]:plan["x0"][j] + size]
                crops.append(N.dihedral(c, t))
            x = (torch.stack(crops).float() / 255.0 - mean) / std
            h = run_layers(x, bi)  # (B, L, トークン, D)
            if h.shape[2] != n_prefix + grid * grid:
                raise ValueError(f"{tag.name}: 出力のトークンの数 {h.shape[2]} が，先頭の {n_prefix} と格子 {grid} × {grid}"
                                 f"（切り出し {size}，パッチ {patch}）の和でない")
            vmax = max(vmax, float(h.abs().amax()))
            for b, s in enumerate(ss):
                ids = torch.from_numpy(fps[s][0]).to(device) + n_prefix
                rows = torch.cat([torch.arange(n_prefix, device=device), ids])
                v = h[b][:, rows].transpose(0, 1).clamp(-65000, 65000).half().cpu().numpy()  # (行, L, D)
                feats[sample_off[s]:sample_off[s + 1]] = v
            if bi % 100 == 0:
                log(f"{tag.name}: {i + len(ss)}/{n_samples}（{time.time() - t0:.0f} 秒）")
    finally:
        close()
    feats.flush()
    del feats
    (out_dir / "feats.tmp.npy").rename(out_dir / "feats.npy")
    np.savez(out_dir / "meta.npz", sample_off=sample_off, nucleus=np.repeat(np.arange(len(plan["image"])), VIEWS),
             view=np.tile(np.arange(VIEWS), len(plan["image"])), kind=kind, geo=geo, n_prefix=n_prefix, grid=grid)
    log(f"{tag.name}: 書いた（{time.time() - t0:.0f} 秒，値の絶対値の最大 {vmax:.0f}）")


# ---------------------------------------------------------------------------- ヘッド

class LayerTokens:
    """``feats.npy`` と ``meta.npz`` から，サンプルの系列を作る．"""

    def __init__(self, d: Path, mode: str = "tokens"):
        self.feats = np.load(d / "feats.npy", mmap_mode="r")
        m = np.load(d / "meta.npz")
        self.off, self.nucleus, self.view = m["sample_off"], m["nucleus"], m["view"]
        self.kind, self.geo, self.n_prefix = m["kind"], m["geo"], int(m["n_prefix"])
        self.L, self.D = self.feats.shape[1:]
        self.mode = mode
        self.n_kinds = self.n_prefix + 1

    def batch(self, samples: np.ndarray) -> dict[str, Tensor]:
        seqs, lay, kin, geo = [], [], [], []
        L = self.L
        for s in samples:
            a, b = self.off[s], self.off[s + 1]
            f = np.asarray(self.feats[a:b])  # (行, L, D)
            k, g = self.kind[a:b], self.geo[a:b]
            if self.mode == "pool":
                fp = k == self.n_prefix
                w = g[fp, 2] / g[fp, 2].sum()
                f = np.einsum("r,rld->ld", w, f[fp].astype(np.float32)).astype(np.float16)[None]  # (1, L, D)
                k = np.array([self.n_prefix], np.int8)
                g = np.zeros((1, 3), np.float32)
            r = f.shape[0]
            seqs.append(f.reshape(r * L, -1))
            lay.append(np.tile(np.arange(L), r))
            kin.append(np.repeat(k, L))
            geo.append(np.repeat(g, L, 0))
        n = max(len(x) for x in seqs)
        B = len(samples)
        X = np.zeros((B, n, self.D), np.float16)
        Ly = np.zeros((B, n), np.int64)
        K = np.zeros((B, n), np.int64)
        G = np.zeros((B, n, 3), np.float32)
        pad = np.ones((B, n), bool)
        for i in range(B):
            m = len(seqs[i])
            X[i, :m], Ly[i, :m], K[i, :m], G[i, :m], pad[i, :m] = seqs[i], lay[i], kin[i], geo[i], False
        return {"x": torch.from_numpy(X), "layer": torch.from_numpy(Ly), "kind": torch.from_numpy(K),
                "geo": torch.from_numpy(G), "pad": torch.from_numpy(pad)}


class HeadNet(nn.Module):
    def __init__(self, n_layers: int, dim_in: int, n_kinds: int, n_classes: int, dim: int = 256, depth: int = 2,
                 heads: int = 8, drop: float = 0.1):
        super().__init__()
        self.ln_w = nn.Parameter(torch.ones(n_layers, dim_in))
        self.ln_b = nn.Parameter(torch.zeros(n_layers, dim_in))
        self.proj = nn.Linear(dim_in, dim)
        self.layer_emb = nn.Embedding(n_layers, dim)
        self.kind_emb = nn.Embedding(n_kinds, dim)
        self.geo = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.slot = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.slot, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, drop, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Dropout(drop), nn.Linear(dim, n_classes))
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor, layer: Tensor, kind: Tensor, geo: Tensor, pad: Tensor) -> Tensor:
        x = F.layer_norm(x.float(), (x.shape[-1],))
        x = x * self.ln_w[layer] + self.ln_b[layer]  # ブロックごとの LayerNorm
        h = self.proj(x) + self.layer_emb(layer) + self.kind_emb(kind) + self.geo(geo)
        h = self.drop(h)
        h = torch.cat([self.slot.expand(len(h), -1, -1), h], 1)
        pad = torch.cat([torch.zeros_like(pad[:, :1]), pad], 1)
        h = self.enc(h, src_key_padding_mask=pad)
        return self.out(self.norm(h[:, 0]))


# ---------------------------------------------------------------------------- 学習と評価

def _to(d: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in d.items()}


@torch.no_grad()
def predict(net: HeadNet, src: LayerTokens, nuclei: np.ndarray, device: torch.device, batch: int = 128
            ) -> tuple[np.ndarray, np.ndarray]:
    """核ごとの (view 0 の確率，8 通りの平均の確率)（n, K）．"""
    net.eval()
    samples = (nuclei[:, None] * VIEWS + np.arange(VIEWS)).reshape(-1)
    probs = []
    for i in range(0, len(samples), batch):
        b = _to(src.batch(samples[i:i + batch]), device)
        with autocast(device):
            z = net(**b)
        probs.append(z.float().softmax(1).cpu())
    p = torch.cat(probs).numpy().reshape(len(nuclei), VIEWS, -1)
    return p[:, 0], p.mean(1)


def train(src: LayerTokens, labels: np.ndarray, train_nuclei: np.ndarray, val_nuclei: np.ndarray | None,
          n_classes: int, device: torch.device, settings: dict, seed: int, stop: int | None = None,
          log: Callable[[str], None] = print) -> tuple[HeadNet, list[dict]]:
    """ヘッドを学習する．``val_nuclei`` があればエポックごとに Macro-F1 を記録する．``stop`` のエポックで止める．"""
    st = settings
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = HeadNet(src.L, src.D, src.n_kinds, n_classes, st["dim"], st["depth"], st["heads"], st["drop"]).to(device)
    cw = torch.from_numpy(N.class_weights(labels[train_nuclei], n_classes)).float().to(device)
    cw = cw / (cw[labels[train_nuclei]].mean())
    opt = torch.optim.AdamW(net.parameters(), lr=st["lr"], weight_decay=st["weight_decay"])
    samples = (train_nuclei[:, None] * VIEWS + np.arange(VIEWS)).reshape(-1)
    bs = st["batch"]
    steps_per_epoch = math.ceil(len(samples) / bs)
    total = steps_per_epoch * st["epochs"]
    warm = steps_per_epoch * st["warmup_epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    # float16 の自動混合精度では損失を拡大して逆伝播する（bfloat16 と float32 では何もしない）
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype(device) == torch.float16)
    y_all = torch.from_numpy(labels).to(device)
    nuc_of = torch.from_numpy(src.nucleus).to(device)
    curve = []
    last = stop or st["epochs"]
    for ep in range(1, last + 1):
        net.train()
        order = rng.permutation(samples)
        tl, t0 = 0.0, time.time()
        for i in range(0, len(order), bs):
            sb = order[i:i + bs]
            b = _to(src.batch(sb), device)
            y = y_all[nuc_of[torch.from_numpy(sb).to(device)]]
            with autocast(device):
                z = net(**b)
            loss = F.cross_entropy(z.float(), y, weight=cw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += float(loss) * len(sb)
        row = {"epoch": ep, "loss": tl / len(order), "seconds": time.time() - t0}
        if val_nuclei is not None and len(val_nuclei):
            p0, pm = predict(net, src, val_nuclei, device)
            yv = labels[val_nuclei]
            row.update(macro_f1=N.macro_f1(yv, p0.argmax(1), n_classes),
                       macro_f1_tta=N.macro_f1(yv, pm.argmax(1), n_classes))
        curve.append(row)
    return net, curve


def run(src: LayerTokens, data: dict, folds: Sequence[Sequence[str]], device: torch.device, settings: dict,
        inner: int = 4, seed: int = 0, fold_ids: Sequence[int] | None = None,
        log: Callable[[str], None] = print) -> dict:
    """組ごとの交差検証（``fold_ids`` の組だけ．1 から数える）．"""
    nuc = pd.DataFrame(data["nuclei"])
    classes = data["classes"]
    k = len(classes)
    labels = nuc.label.to_numpy()
    case = nuc.case.to_numpy()
    all_cases = sorted(set(case))
    fold_rows, nuc_rows, curves = [], [], []
    for fi, test_cases in enumerate(folds, 1):
        if fold_ids and fi not in fold_ids:
            continue
        test_cases = list(test_cases)
        train_cases = [c for c in all_cases if c not in test_cases]
        groups = N.inner_groups(train_cases, inner, seed * 1000 + fi)
        inner_curves = []
        for gi, val in enumerate(groups):
            tr = np.nonzero(np.isin(case, [c for c in train_cases if c not in val]))[0]
            va = np.nonzero(np.isin(case, val))[0]
            _, cv = train(src, labels, tr, va, k, device, settings, seed * 100 + fi * 10 + gi, log=log)
            for r in cv:
                curves.append({"fold": fi, "inner": gi + 1, **r})
            inner_curves.append([r["macro_f1_tta"] for r in cv])
            log(f"組 {fi} 内側 {gi + 1}: Macro-F1（TTA）最大 {max(inner_curves[-1]):.3f}（エポック "
                f"{int(np.argmax(inner_curves[-1])) + 1}），1 エポック {np.mean([r['seconds'] for r in cv]):.0f} 秒")
        mean = np.mean(inner_curves, 0)
        best = int(np.argmax(mean)) + 1
        tr = np.nonzero(np.isin(case, train_cases))[0]
        te = np.nonzero(np.isin(case, test_cases))[0]
        net, cv = train(src, labels, tr, None, k, device, settings, seed * 100 + fi * 10 + 9, stop=best, log=log)
        for r in cv:
            curves.append({"fold": fi, "inner": 0, **r})
        p0, pm = predict(net, src, te, device)
        y = labels[te]
        row = {"fold": fi, "n": len(te), "epochs": best, "inner_macro_f1_tta": float(mean[best - 1]),
               "accuracy": float((p0.argmax(1) == y).mean()), "macro_f1": N.macro_f1(y, p0.argmax(1), k),
               "accuracy_tta": float((pm.argmax(1) == y).mean()), "macro_f1_tta": N.macro_f1(y, pm.argmax(1), k)}
        fold_rows.append(row)
        log(f"組 {fi}: エポック {best}，Accuracy {row['accuracy']:.3f}（TTA {row['accuracy_tta']:.3f}），"
            f"Macro-F1 {row['macro_f1']:.3f}（TTA {row['macro_f1_tta']:.3f}）")
        for a, j in enumerate(te):
            r = nuc.iloc[j]
            nuc_rows.append({"image": data["image_names"][int(r.image)], "nucleus": int(r.nucleus), "case": r.case,
                             "fold": fi, "label": classes[int(r.label)], "pred": classes[int(p0[a].argmax())],
                             "pred_tta": classes[int(pm[a].argmax())],
                             **{f"p_{classes[c]}": float(p0[a, c]) for c in range(k)},
                             **{f"ptta_{classes[c]}": float(pm[a, c]) for c in range(k)}})
    return {"folds": pd.DataFrame(fold_rows), "nuclei": pd.DataFrame(nuc_rows), "curves": pd.DataFrame(curves)}


def write(out: Path, r: dict, classes: Sequence[str], meta: dict) -> dict:
    """結果を書き，5 組の平均と標準偏差を返す（組がそろっていれば）．"""
    out.mkdir(parents=True, exist_ok=True)
    r["folds"].to_csv(out / "folds.csv", index=False)
    r["nuclei"].to_csv(out / "nuclei.csv", index=False)
    r["curves"].to_csv(out / "curves.csv", index=False)
    summ = {}
    for col in ("accuracy", "macro_f1", "accuracy_tta", "macro_f1_tta"):
        summ[f"{col}_mean"] = float(r["folds"][col].mean())
        summ[f"{col}_sd"] = float(r["folds"][col].std(ddof=1))
    for pred in ("pred", "pred_tta"):
        n = r["nuclei"]
        conf = pd.crosstab(pd.Categorical(n.label, classes), pd.Categorical(n[pred], classes), dropna=False)
        frac = conf.div(conf.sum(axis=1).replace(0, 1), axis=0)
        pd.concat({"count": conf, "fraction": frac}, axis=1).to_csv(out / f"confusion_{pred}.csv")
    (out / "config.json").write_text(json.dumps({**meta, "summary": summ}, ensure_ascii=False, indent=1, default=str))
    return summ
