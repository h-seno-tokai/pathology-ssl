"""ルーティングの解析の統計．使用頻度は (スライド, 倍率) ごとのエキスパートの選ばれた割合で，各成分の平方根をとって
（Hellinger 変換）使い，使用頻度どうしの違いはそのユークリッド距離で測る．

- 寄与の分解: 多変量の線形回帰（説明変数はダミー変数）の調整済み R²．ある要因の固有分は，全要因のモデルの値から，
  その要因を除いたモデルの値を引いたもの．共有分は，全要因のモデルの値から固有分の和を引いたもの．
- 層の中での効果: 層（例: 施設）ごとの平均を引いたばらつきのうち，層の中でラベル（例: がん種）ごとの平均の違いで
  説明できる割合（R²）．層とラベルの組に 1 行しかないとき（スライドを層とした倍率）は，ラベルの効果を層によらず
  共通とする．並べ替えの検定は，層の中でラベルを患者の単位で並べ替える．効果の大きさは，偶然の分を割り引いた
  調整済み R² でも示す（並べ替えでは行数，層の数，組の数が変わらないので，p 値は調整の前後で同じ）．
- 多重比較: Benjamini–Hochberg 法．
- ラベル × エキスパートの回数の表（``label_expert_counts``．トークンが選んだ top-k の k 個をそれぞれ 1 回と数える）．
"""

from __future__ import annotations

import numpy as np


def hellinger(counts: np.ndarray) -> np.ndarray:
    c = counts.astype(np.float64)
    tot = c.sum(1, keepdims=True)
    return np.sqrt(c / np.maximum(tot, 1))


def _dummies(codes: np.ndarray) -> np.ndarray:
    u, inv = np.unique(codes, return_inverse=True)
    d = np.zeros((len(codes), len(u)), dtype=np.float64)
    d[np.arange(len(codes)), inv] = 1.0
    return d[:, 1:]


def adjusted_r2(y: np.ndarray, factors: list[np.ndarray]) -> float:
    n = y.shape[0]
    x = np.concatenate([np.ones((n, 1))] + [_dummies(f) for f in factors], axis=1)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    rss = float(((y - x @ beta) ** 2).sum())
    tss = float(((y - y.mean(0)) ** 2).sum())
    if tss <= 0:
        return float("nan")
    p = int(np.linalg.matrix_rank(x)) - 1
    r2 = 1 - rss / tss
    if n - p - 1 <= 0:
        return float("nan")
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)


def decompose(y: np.ndarray, factors: dict[str, np.ndarray]) -> dict[str, float]:
    """要因ごとの固有分と，共有分，全体の調整済み R²．"""
    names = list(factors)
    full = adjusted_r2(y, [factors[k] for k in names])
    out = {"total": full}
    uniq = 0.0
    for k in names:
        rest = adjusted_r2(y, [factors[j] for j in names if j != k])
        out[f"unique_{k}"] = full - rest
        uniq += full - rest
    out["shared"] = full - uniq
    return out


def within_r2(y: np.ndarray, labels: np.ndarray, strata: np.ndarray, common: bool = False) -> float:
    """層ごとの平均を引いたばらつきのうち，ラベルで説明できる割合．

    既定では，層の中でのラベルごとの平均の違いで説明する（ラベルの効果は層ごとに違ってよい）．
    ``common`` なら，ラベルの効果を層によらず共通とし，層ごとの平均を引いたラベルのダミー変数への回帰で説明する．
    層とラベルの組に 1 行しかないとき（スライドを層とした倍率）は，既定のままだと常に 1 になるので，こちらを使う．
    """
    s_inv = np.unique(strata, return_inverse=True)[1].reshape(-1)

    def stratum_mean(a: np.ndarray) -> np.ndarray:
        mean = np.zeros((s_inv.max() + 1, a.shape[1]))
        np.add.at(mean, s_inv, a)
        return (mean / np.bincount(s_inv)[:, None])[s_inv]

    s_mean = stratum_mean(y)
    tot = float(((y - s_mean) ** 2).sum())
    if tot <= 0:
        return float("nan")
    if common:
        x = _dummies(labels)
        x = x - stratum_mean(x)
        beta, *_ = np.linalg.lstsq(x, y - s_mean, rcond=None)
        return float(((x @ beta) ** 2).sum()) / tot
    l_inv = np.unique(labels, return_inverse=True)[1].reshape(-1)
    c_inv = np.unique(np.stack([s_inv, l_inv], 1), axis=0, return_inverse=True)[1].reshape(-1)
    c_mean = np.zeros((c_inv.max() + 1, y.shape[1]))
    np.add.at(c_mean, c_inv, y)
    c_mean /= np.bincount(c_inv)[:, None]
    return float(((c_mean[c_inv] - s_mean) ** 2).sum()) / tot


def adjusted_within_r2(r2: float, labels: np.ndarray, strata: np.ndarray, common: bool = False) -> float:
    """``within_r2`` の値を調整済み R² にする．

    層ごとの平均を引いたばらつきの自由度は n - S（S は層の数）．既定では，層とラベルの組（c 個）ごとの平均で説明するので，
    残りの自由度は n - c で，1 - (1 - R²)(n - S)/(n - c)．``common`` なら，説明に使うのは層ごとの平均を引いたラベルの
    ダミー変数（階数 p）なので，1 - (1 - R²)(n - S)/(n - S - p)．
    """
    n = len(labels)
    s_inv = np.unique(strata, return_inverse=True)[1].reshape(-1)
    n_strata = int(s_inv.max()) + 1
    if common:
        x = _dummies(labels)
        mean = np.zeros((n_strata, x.shape[1]))
        np.add.at(mean, s_inv, x)
        x = x - (mean / np.bincount(s_inv)[:, None])[s_inv]
        resid = n - n_strata - int(np.linalg.matrix_rank(x))
    else:
        l_inv = np.unique(labels, return_inverse=True)[1].reshape(-1)
        resid = n - len(np.unique(np.stack([s_inv, l_inv], 1), axis=0))
    if resid <= 0 or not np.isfinite(r2):
        return float("nan")
    return 1 - (1 - r2) * (n - n_strata) / resid


def permutation_test(y: np.ndarray, labels: np.ndarray, strata: np.ndarray, units: np.ndarray | None = None,
                     n_perm: int = 1000, seed: int = 0, common: bool = False) -> tuple[float, float]:
    """層の中でラベルを単位（患者など．単位の中ではラベルが同じ）ごとに並べ替える検定．(R², p 値) を返す．
    ``common`` は ``within_r2`` に渡す．"""
    rng = np.random.default_rng(seed)
    obs = within_r2(y, labels, strata, common)
    if units is None:
        units = np.arange(len(labels))
    u, u_inv = np.unique(units, return_inverse=True)
    u_label = np.zeros(len(u), dtype=labels.dtype)
    u_label[u_inv] = labels
    u_stratum = np.zeros(len(u), dtype=strata.dtype)
    u_stratum[u_inv] = strata
    groups = [np.flatnonzero(u_stratum == s) for s in np.unique(u_stratum)]
    hits = 0
    for _ in range(n_perm):
        perm = u_label.copy()
        for g in groups:
            perm[g] = u_label[rng.permutation(g)]
        if within_r2(y, perm[u_inv], strata, common) >= obs - 1e-12:
            hits += 1
    return obs, (hits + 1) / (n_perm + 1)


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def label_expert_counts(topi: np.ndarray, labels: np.ndarray, n_labels: int, n_experts: int,
                        keep: np.ndarray | None = None) -> np.ndarray:
    """topi (トークン, k)，labels (トークン,) からラベル × エキスパートの回数の表（int64）．"""
    topi, labels = np.asarray(topi), np.asarray(labels)
    if keep is not None:
        topi, labels = topi[keep], labels[keep]
    k = topi.shape[1]
    flat = np.repeat(labels.astype(np.int64), k) * n_experts + topi.reshape(-1).astype(np.int64)
    return np.bincount(flat, minlength=n_labels * n_experts).reshape(n_labels, n_experts)
