"""特徴の指標．実効的な次元（RankMe）と，k 近傍法による当てやすさ（balanced accuracy）．

k 近傍法は，コサイン類似度で近い k 個のラベルの多数決で当てる（同点は類似度の和が大きい方）．
同じ患者の点は近傍の候補から除く．``strata`` を与えると，同じ層（例: 同じがん種）の点だけを候補にする．
問いと候補を別の集合にもできる（``knn_predict_cross``．例: 倍率 A の特徴を候補，倍率 B の特徴を問いにする）．
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def rankme_of_singular_values(s: Tensor, eps: float = 1e-12) -> float:
    """特異値 s を和が 1 になるように割った分布の，エントロピーの指数（RankMe）．"""
    p = s / s.sum().clamp_min(eps) + eps
    return float(torch.exp(-(p * p.log()).sum()))


def effective_rank(z: Tensor, eps: float = 1e-12) -> float:
    """特徴の行列 (N, D) の特異値の RankMe（``rankme_of_singular_values``）．"""
    return rankme_of_singular_values(torch.linalg.svdvals(z.float()), eps)


RANK_MIN_RATIO = 4  # 中心化した RankMe を測るのに要る枚数 ÷ 次元


def effective_rank_centered(z: Tensor, min_ratio: float = RANK_MIN_RATIO, eps: float = 1e-12) -> float | None:
    """特徴の行列 (N, D) を列ごとに中心化してから測る RankMe（``effective_rank``）．N が ``min_ratio`` × D に足りなければ
    None（枚数が次元より十分多くないと，値が枚数で頭打ちになり次元の比べにならない）．"""
    n, d = z.shape
    if n < min_ratio * d:
        return None
    z = z.float()
    return effective_rank(z - z.mean(0, keepdim=True), eps)


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    classes = np.unique(y_true)
    if len(classes) == 0:
        return float("nan")
    return float(np.mean([(y_pred[y_true == c] == c).mean() for c in classes]))


@torch.no_grad()
def knn_vote(sim: Tensor, labels: Tensor, k: int = 20, n_cls: int | None = None) -> Tensor:
    """類似度の行列 (Q, G)（候補でない所は -inf）から，各行を近い k 個の候補のラベル (G,) の多数決で当てる．
    同点は類似度の和が大きい方．候補がなければ -1．"""
    q, g = sim.shape
    if g == 0:
        return torch.full((q,), -1, dtype=torch.long, device=sim.device)
    n_cls = int(labels.max()) + 1 if n_cls is None else n_cls
    val, idx = sim.topk(min(k, g), dim=1)
    ok = torch.isfinite(val)
    lab = labels[idx]
    votes = torch.zeros(q, n_cls, device=sim.device)
    votes.scatter_add_(1, lab.masked_fill(~ok, 0), ok.float())
    tie = torch.zeros(q, n_cls, device=sim.device)
    tie.scatter_add_(1, lab.masked_fill(~ok, 0), torch.where(ok, val, torch.zeros_like(val)))
    pred = (votes + 1e-6 * tie).argmax(1)
    return torch.where(ok.any(1), pred, torch.full_like(pred, -1))


@torch.no_grad()
def knn_predict(z: Tensor, labels: Tensor, patients: Tensor, k: int = 20, strata: Tensor | None = None,
                chunk: int = 4096) -> Tensor:
    """各点のラベルを，ほかの点（同じ患者を除く）の近い k 個の多数決で当てる．候補がなければ -1．"""
    z = F.normalize(z.float(), dim=-1)
    n = z.shape[0]
    n_cls = int(labels.max()) + 1 if n else 0
    out = torch.full((n,), -1, dtype=torch.long, device=z.device)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        sim = z[a:b] @ z.T
        bad = patients[a:b].view(-1, 1) == patients.view(1, -1)
        if strata is not None:
            bad |= strata[a:b].view(-1, 1) != strata.view(1, -1)
        out[a:b] = knn_vote(sim.masked_fill(bad, float("-inf")), labels, k, n_cls)
    return out


@torch.no_grad()
def knn_predict_cross(query: Tensor, q_patients: Tensor, gallery: Tensor, g_labels: Tensor, g_patients: Tensor,
                      k: int = 20, chunk: int = 4096) -> Tensor:
    """問いの各点のラベルを，候補の集合（問いと同じ患者の点を除く）の近い k 個の多数決で当てる．候補がなければ -1．"""
    q = F.normalize(query.float(), dim=-1)
    g = F.normalize(gallery.float(), dim=-1)
    n_cls = int(g_labels.max()) + 1 if g.shape[0] else 0
    out = torch.full((q.shape[0],), -1, dtype=torch.long, device=q.device)
    for a in range(0, q.shape[0], chunk):
        b = min(q.shape[0], a + chunk)
        bad = q_patients[a:b].view(-1, 1) == g_patients.view(1, -1)
        out[a:b] = knn_vote((q[a:b] @ g.T).masked_fill(bad, float("-inf")), g_labels, k, n_cls)
    return out


def knn_balanced_accuracy(z: Tensor, labels: Tensor, patients: Tensor, k: int = 20,
                          strata: Tensor | None = None) -> float:
    pred = knn_predict(z, labels, patients, k=k, strata=strata)
    y = labels.cpu().numpy()
    p = pred.cpu().numpy()
    keep = p >= 0
    if strata is None:
        return balanced_accuracy(y[keep], p[keep])
    # 層ごとの balanced accuracy の平均（層ごとに当てる対象のクラスが違うため）
    s = strata.cpu().numpy()
    vals = [balanced_accuracy(y[keep & (s == v)], p[keep & (s == v)]) for v in np.unique(s[keep])
            if len(np.unique(y[s == v])) > 1]
    return float(np.mean(vals)) if vals else float("nan")
