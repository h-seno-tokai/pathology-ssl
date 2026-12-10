"""ルーティングの解析: エキスパートの選び方と，トークンや症例のラベルの関係．

- トークンのラベル: 領域の左上を (X, Y) とすると，トークン（行 r，列 c．番号 14r + c）は [X+16c, X+16c+16) × [Y+16r, Y+16r+16)
  を表す．物体（核など）の輪郭を格子に塗り，各トークンで覆う面積が最も大きい物体の種類をラベルとする．覆う面積がトークンの
  半分未満なら「なし」（種類の数 T を番号とする）．
- 種類との関係: 表はラベル × エキスパートで，各トークンが選んだ k 個をそれぞれ 1 回と数え，すべての領域で足す．ブロックごとに
  ``normalized_mi``（I(E; L) / H(E)）を，すべてのトークンと，物体のあるトークンだけの 2 通りで出す．トークンの平均の明るさを
  4 段階に分けた層での ``conditional_mi`` も出す．偶然の値は，各領域の中でトークンのラベルを並べ替えて表を作り直すことを
  ``n_perm`` 回（乱数の種 0）繰り返して求め，その平均と，観測値以上になった割合（(回数 + 1) / (n_perm + 1)）を出す．
- 症例のラベルとの関係: 症例ごとに E 個のエキスパートの選ばれた割合の平方根を作り（Hellinger 変換），``permutation_test``
  （``pathssl.eval.routing``）で，層の中でラベルを並べ替えて検定する．
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pathssl.eval.routing import benjamini_hochberg, hellinger, label_expert_counts, permutation_test
from pathssl.train.records import conditional_mi, normalized_mi

TOKEN = 16
GRID = 14


def token_labels(contours: Sequence[np.ndarray], types: Sequence[int], x0: int, y0: int, n_types: int,
                 grid: int = GRID, token: int = TOKEN) -> np.ndarray:
    """領域（左上 (x0, y0)，一辺 grid × token）のトークンのラベル（長さ grid²，int64）．輪郭はレベル 0 の (x, y) の頂点の列．"""
    from PIL import Image, ImageDraw

    side = grid * token
    best = np.zeros(grid * grid)
    label = np.full(grid * grid, n_types, dtype=np.int64)
    for poly, t in zip(contours, types):
        # parquet から読んだ輪郭は頂点の配列の配列（object）になるので，頂点ごとに数値にする
        p = np.array([np.asarray(v, dtype=np.float64) for v in poly]).reshape(-1, 2) - [x0, y0]
        if len(p) < 3 or p[:, 0].max() < 0 or p[:, 1].max() < 0 or p[:, 0].min() >= side or p[:, 1].min() >= side:
            continue
        im = Image.new("L", (side, side), 0)
        ImageDraw.Draw(im).polygon([tuple(v) for v in p], fill=1, outline=1)
        cover = np.asarray(im, dtype=np.int64).reshape(grid, token, grid, token).sum(axis=(1, 3)).reshape(-1)
        upd = cover > best
        best[upd] = cover[upd]
        label[upd] = int(t)
    label[best < token * token / 2] = n_types
    return label


# ラベル × エキスパートの回数の表（数え方は pathssl.eval.routing と共有．pathssl.analysis.routing も使う）
label_expert_table = label_expert_counts


def brightness_strata(images_mean: np.ndarray, n: int = 4) -> np.ndarray:
    """トークンの平均の明るさを，全体の分位点で n 段階に分けた番号．"""
    q = np.quantile(images_mean, np.linspace(0, 1, n + 1)[1:-1])
    return np.searchsorted(q, images_mean, side="right")


def _stratified_table(topi, labels, strata, n_labels, n_experts, keep):
    """(ラベル, 層) ごとの表と，各行の層の番号（``conditional_mi`` に渡す）．"""
    n_s = int(strata.max()) + 1
    t = label_expert_table(topi, labels * n_s + strata, n_labels * n_s, n_experts, keep)
    rows_stratum = np.tile(np.arange(n_s), n_labels)
    return t, rows_stratum


def token_type_stats(topi: np.ndarray, labels: np.ndarray, region: np.ndarray, strata: np.ndarray, n_types: int,
                     n_experts: int, n_perm: int = 1000, seed: int = 0) -> dict[str, float]:
    """1 つのブロックの値．topi は (トークン, k)，labels・region（領域の番号）・strata（明るさの層）は (トークン,)．"""
    n_labels = n_types + 1
    obj = labels < n_types

    def stats(lab):
        out = {"nmi_all": normalized_mi(label_expert_table(topi, lab, n_labels, n_experts)),
               "nmi_objects": normalized_mi(label_expert_table(topi, lab, n_labels, n_experts, lab < n_types))}
        t, s = _stratified_table(topi, lab, strata, n_labels, n_experts, None)
        out["cmi_all"] = conditional_mi(t, s)
        t, s = _stratified_table(topi, lab, strata, n_labels, n_experts, lab < n_types)
        out["cmi_objects"] = conditional_mi(t, s)
        return out

    obs = stats(labels)
    rng = np.random.default_rng(seed)
    order = np.argsort(region, kind="stable")
    bounds = np.flatnonzero(np.diff(region[order])) + 1
    groups = np.split(order, bounds)
    null = {k: [] for k in obs}
    for _ in range(n_perm):
        perm = labels.copy()
        for g in groups:
            perm[g] = labels[rng.permutation(g)]
        for k, v in stats(perm).items():
            null[k].append(v)
    out = dict(obs)
    out["n_object_tokens"] = int(obj.sum())
    for k, v in null.items():
        v = np.asarray(v)
        out[f"{k}_chance"] = float(np.nanmean(v)) if len(v) else float("nan")
        out[f"{k}_p"] = float(((v >= obs[k] - 1e-12).sum() + 1) / (len(v) + 1)) if len(v) else float("nan")
    return out


def case_usage(topi: np.ndarray, case_index: np.ndarray, n_cases: int, n_experts: int) -> np.ndarray:
    """症例 × エキスパートの選ばれた回数．topi は (トークン, k)，case_index は (トークン,)．"""
    k = topi.shape[1]
    c = np.zeros((n_cases, n_experts), dtype=np.int64)
    np.add.at(c, (np.repeat(case_index, k), topi.reshape(-1).astype(np.int64)), 1)
    return c


def case_label_tests(usage: np.ndarray, labels: np.ndarray, groups: np.ndarray, n_perm: int = 1000) -> dict[str, tuple[float, float]]:
    """症例のラベルの検定（層はグループ）と，グループの検定（層はラベル）．値は (層の中の R²，p 値)．"""
    y = hellinger(usage)
    return {"label_given_group": permutation_test(y, labels, groups, n_perm=n_perm),
            "group_given_label": permutation_test(y, groups, labels, n_perm=n_perm)}


__all__ = ["benjamini_hochberg", "brightness_strata", "case_label_tests", "case_usage", "label_expert_table",
           "token_labels", "token_type_stats"]
