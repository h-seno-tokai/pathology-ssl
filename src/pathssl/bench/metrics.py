"""指標と区間．

- 分類: 正解率，クラスごとの正解率，混同行列，AUROC（one-vs-rest のマクロ平均）．
- 区間: 症例を単位にしたブートストラップ．症例 i の値 c_i（例: 乱数の種を変えた回の正誤の平均）を復元抽出して平均を求めることを
  2,000 回繰り返し，2.5% 点と 97.5% 点をとる．抽出の添字は ``bootstrap_indices``（numpy の ``default_rng(0)``）で作り，
  すべてのモデルで共通に使う．2 つのモデルの差は，同じ添字で c_i の差の平均を求めて同じように出す．
- 数の回帰: 種類ごとの MAE．下限の目安は，学習用の領域の種類ごとの中央値を常に答えたときの MAE．
  主な指標は，種類ごとの MAE を下限の目安の MAE で割った値の，種類の平均（1 なら画像を見ないのと同じ，0 なら誤差がない）．
"""

from __future__ import annotations

import numpy as np

N_BOOT = 2000


def accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    return float((np.asarray(y) == np.asarray(pred)).mean()) if len(y) else float("nan")


def per_class_accuracy(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    y, pred = np.asarray(y), np.asarray(pred)
    return np.array([(pred[y == c] == c).mean() if (y == c).any() else np.nan for c in range(n_classes)])


def confusion(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    m = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(m, (np.asarray(y), np.asarray(pred)), 1)
    return m


def auroc(y: np.ndarray, probs: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    if probs.shape[1] == 2:
        return float(roc_auc_score(y, probs[:, 1]))
    return float(roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=np.arange(probs.shape[1])))


def bootstrap_indices(n: int, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def bootstrap_ci(values: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    """(平均，2.5% 点，97.5% 点)．``values`` は症例ごとの値（``idx`` と同じ症例の並び）．"""
    v = np.asarray(values, dtype=np.float64)
    means = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mae(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """種類ごとの MAE（y，pred は [N, K]）．"""
    return np.abs(np.asarray(pred, np.float64) - np.asarray(y, np.float64)).mean(0)


def median_baseline(y_train: np.ndarray) -> np.ndarray:
    """学習用の領域の種類ごとの中央値（画像を見ずに答える一定の値）．"""
    return np.median(np.asarray(y_train, np.float64), axis=0)


def normalized_mae(y: np.ndarray, pred: np.ndarray, baseline: np.ndarray) -> float:
    """種類ごとの MAE を，``baseline`` を常に答えたときの MAE で割った値の平均．"""
    y = np.asarray(y, np.float64)
    ref = np.abs(y - baseline[None]).mean(0)
    return float(np.mean(mae(y, pred) / np.maximum(ref, 1e-12)))
