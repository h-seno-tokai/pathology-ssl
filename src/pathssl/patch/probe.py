"""凍結したパッチトークンに付けるトークンごとの線形のヘッド．

- 画素の特徴: パッチトークンの格子 (n×n) から，入力の画素の中心の位置の特徴を双線形補間で求める（角を合わせない補間で，
  端は端のトークンの値に留める）．``F.interpolate(mode="bilinear", align_corners=False)`` で格子を画素に広げた値と同じ．
  補間の重みの和は 1 なので，トークンごとの logit を広げた値は，補間した特徴に同じ線形のヘッドを掛けた値と一致する．
- 標準化: 学習用の画素の特徴の平均と標準偏差で，次元ごとに標準化する．
- ヘッド: L2 正則化のロジスティック回帰（2 クラスは logit 1 個とシグモイド，多クラスは softmax）を L-BFGS で解く．
  目的関数は ``Σ_i w_i ℓ_i / N + ||W||² / (2 C N)``（w は平均が 1 になるように割る．bias は正則化しない）．
  scikit-learn の ``C Σ w_i ℓ_i + ||W||²/2`` を C N で割ったもので，同じ解になる．
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def c_grid(lo: float = 1e-6, hi: float = 1e5, n: int = 8) -> list[float]:
    """正則化の係数 C の候補（対数で等間隔）．"""
    return [float(c) for c in np.logspace(np.log10(lo), np.log10(hi), n)]


def token_grid(patch: Tensor) -> Tensor:
    """パッチトークン (B, n*n, D) を (B, D, n, n) にする（行が先の並び）．"""
    b, m, d = patch.shape
    n = int(round(m ** 0.5))
    if n * n != m:
        raise ValueError(f"パッチトークンの数 {m} が正方の格子でない")
    return patch.transpose(1, 2).reshape(b, d, n, n)


def sample_pixels(grid: Tensor, yx: Tensor, size: int) -> Tensor:
    """格子 (B, D, n, n) から，画素 (B, P, 2)（行，列．0〜size-1 の整数）の中心の位置の特徴 (B, P, D) を双線形補間で求める．"""
    y = (2.0 * (yx[..., 0].float() + 0.5) / size) - 1.0
    x = (2.0 * (yx[..., 1].float() + 0.5) / size) - 1.0
    g = torch.stack([x, y], dim=-1).unsqueeze(2).to(grid.dtype)  # (B, P, 1, 2)
    out = F.grid_sample(grid, g, mode="bilinear", padding_mode="border", align_corners=False)  # (B, D, P, 1)
    return out.squeeze(-1).transpose(1, 2)


def to_half(x: Tensor, where: str) -> Tensor:
    """特徴を float16 にして溜める前に，float16 に収まる（有限のまま）ことを確かめる（溢れると inf になり，標準化と
    ロジスティック回帰が黙って壊れる）．収まらなければ止める．"""
    h = x.half()
    if not bool(torch.isfinite(h).all()):
        bad = ~torch.isfinite(x)
        raise FloatingPointError(f"{where}: 特徴が float16 に収まらない（非有限 {int(bad.sum())}，"
                                 f"float16 で溢れる {int((~torch.isfinite(h)).sum() - bad.sum())}．最大の絶対値 "
                                 f"{float(x[~bad].abs().max()) if (~bad).any() else float('nan'):.3g}）")
    return h


@dataclass
class Standardizer:
    mean: Tensor
    std: Tensor

    @classmethod
    def fit(cls, x: Tensor, chunk: int = 1 << 16) -> "Standardizer":
        """x (N, D)（float16 でもよい）の次元ごとの平均と標準偏差（float64 で足す）．"""
        s = torch.zeros(x.shape[1], dtype=torch.float64, device=x.device)
        s2 = torch.zeros_like(s)
        for i in range(0, len(x), chunk):
            c = x[i:i + chunk].double()
            s += c.sum(0)
            s2 += (c * c).sum(0)
        m = s / len(x)
        v = (s2 / len(x) - m * m).clamp_min(0)
        return cls(m.float(), v.sqrt().float().clamp_min(1e-6))

    def __call__(self, x: Tensor) -> Tensor:
        return (x.float() - self.mean) / self.std


@dataclass
class Linear:
    """学習したヘッド（標準化した特徴に掛ける）．``weight`` は (D, K)，K は 2 クラスなら 1．"""

    weight: Tensor
    bias: Tensor

    def __call__(self, x: Tensor) -> Tensor:
        return x @ self.weight + self.bias


def fit_logreg(x: Tensor, y: Tensor, n_classes: int, c: float, w: Tensor | None = None, init: Linear | None = None,
               std: Standardizer | None = None, max_iter: int = 1000, tol: float = 1e-6,
               chunk: int = 1 << 16) -> Linear:
    """L2 正則化のロジスティック回帰．y (N,) はクラスの番号．

    x (N, D) は ``std`` があれば標準化の前の特徴（float16 でもよい．塊ごとに float32 にして標準化する），なければ標準化した特徴．
    目的関数の値と勾配は塊ごとに式で求めて足す（大きい x を float32 で写さない）．
    """
    n, d = x.shape
    k = 1 if n_classes == 2 else n_classes
    if init is not None:
        p = torch.cat([init.weight, init.bias.view(1, -1)]).clone()
    else:
        p = torch.zeros(d + 1, k, device=x.device)
    w = torch.ones(n, device=x.device) if w is None else w.float() / w.float().mean()
    lam = 1.0 / (c * n)
    yy = y.float() if k == 1 else y.long()
    p.requires_grad_(True)
    opt = torch.optim.LBFGS([p], lr=1.0, max_iter=max_iter, history_size=20, tolerance_grad=tol,
                            tolerance_change=1e-12, line_search_fn="strong_wolfe")

    @torch.no_grad()
    def closure():
        W, b = p[:-1], p[-1]
        obj = torch.zeros((), dtype=torch.float64, device=x.device)
        gw = torch.zeros_like(W)
        gb = torch.zeros_like(b)
        for i in range(0, n, chunk):
            xc = std(x[i:i + chunk]) if std is not None else x[i:i + chunk].float()
            z = xc @ W + b
            wc = w[i:i + chunk]
            if k == 1:
                yc = yy[i:i + chunk]
                loss = F.binary_cross_entropy_with_logits(z[:, 0], yc, reduction="none")
                r = ((torch.sigmoid(z[:, 0]) - yc) * wc / n).unsqueeze(1)
            else:
                yc = yy[i:i + chunk]
                loss = F.cross_entropy(z, yc, reduction="none")
                r = z.softmax(1)
                r[torch.arange(len(yc), device=x.device), yc] -= 1.0
                r *= (wc / n).unsqueeze(1)
            obj += (loss * wc).sum().double() / n
            gw += xc.T @ r
            gb += r.sum(0)
        obj += 0.5 * lam * (W.double() ** 2).sum()
        p.grad = torch.cat([gw + lam * W, gb.view(1, -1)])
        return obj.float()

    opt.step(closure)
    p = p.detach()
    return Linear(p[:-1].clone(), p[-1].clone())


def predict(head: Linear, std: Standardizer, x: Tensor, chunk: int = 1 << 16) -> Tensor:
    """標準化してヘッドを掛けた logit (N, K)（float32）．"""
    return torch.cat([head(std(x[i:i + chunk])) for i in range(0, len(x), chunk)]) if len(x) else \
        torch.zeros(0, head.weight.shape[1], device=x.device)


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """2|P∩G| / (|P|+|G|)（両方が空なら nan）．"""
    p, g = np.asarray(pred, bool), np.asarray(gt, bool)
    s = p.sum() + g.sum()
    return float(2.0 * (p & g).sum() / s) if s else float("nan")
