"""学習中の記録．値は GPU の上で溜め，``scalar_every`` ステップごとにまとめて取り出して TensorBoard と CSV に書く．

- スカラー: ``add(名前, 値)`` で足し，書き出すときに区間の平均にする．CSV は ``step,tag,value`` の縦長の表．
- 区間（``window`` ステップ）の集計: グループ（倍率，がん種，臓器，施設）ごとのエキスパートの選ばれた回数，
  倍率とがん種ごとの損失の和と枚数，バッチの内訳．区間ごとに配列を貯め，``routing.npz`` に書く．
  エキスパートの選び方とグループの相互情報量を，選び方のエントロピーで割った値（0〜1）もスカラーとして書く．
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


def normalized_mi(counts: np.ndarray) -> float:
    """グループ × エキスパートの回数の表から I(E; G) / H(E)．回数がなければ nan．"""
    c = counts.astype(np.float64)
    n = c.sum()
    if n <= 0:
        return float("nan")
    p = c / n
    pg = p.sum(1, keepdims=True)
    pe = p.sum(0, keepdims=True)
    nz = p > 0
    mi = float((p[nz] * np.log(p[nz] / (pg @ pe)[nz])).sum())
    he = float(-(pe[pe > 0] * np.log(pe[pe > 0])).sum())
    return mi / he if he > 0 else float("nan")


def conditional_mi(counts: np.ndarray, strata: np.ndarray) -> float:
    """層ごとの I(E; G | 層) / H(E | 層)．counts は (G, E)，strata は各グループの層の番号．"""
    num, den = 0.0, 0.0
    total = counts.sum()
    for s in np.unique(strata):
        c = counts[strata == s]
        n = c.sum()
        if n <= 0 or c.shape[0] < 2:
            continue
        w = n / total
        p = c / n
        pe = p.sum(0)
        he = float(-(pe[pe > 0] * np.log(pe[pe > 0])).sum())
        num += w * normalized_mi(c) * he
        den += w * he
    return num / den if den > 0 else float("nan")


class Recorder:
    def __init__(self, run_dir: Path, scalar_every: int, window: int, enabled: bool = True):
        self.run_dir = Path(run_dir)
        self.scalar_every = scalar_every
        self.window = window
        self.enabled = enabled
        self._sums: dict[str, Tensor] = {}
        self._counts: dict[str, int] = {}
        self._tables: dict[str, Tensor] = {}
        self._history: dict[str, list[np.ndarray]] = {}
        self._steps: list[int] = []
        self.tb = None
        self._csv = None
        if enabled:
            from torch.utils.tensorboard import SummaryWriter

            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.tb = SummaryWriter(str(self.run_dir / "tb"))
            new = not (self.run_dir / "scalars.csv").exists()
            self._csv_file = open(self.run_dir / "scalars.csv", "a", newline="", encoding="utf-8")
            self._csv = csv.writer(self._csv_file)
            if new:
                self._csv.writerow(["step", "tag", "value"])
            prev = self.run_dir / "routing.npz"
            if prev.is_file():  # 再開: これまでの区間の集計に続けて足す
                with np.load(prev) as z:
                    self._steps = z["step"].tolist()
                    self._history = {k: list(z[k]) for k in z.files if k != "step"}

    # ------------------------------------------------------------------ スカラー

    def add(self, name: str, value: Tensor | float) -> None:
        if not self.enabled:
            return
        v = value.detach().float() if isinstance(value, Tensor) else torch.tensor(float(value))
        if name in self._sums:
            self._sums[name] = self._sums[name] + v.to(self._sums[name].device)
        else:
            self._sums[name] = v
        self._counts[name] = self._counts.get(name, 0) + 1

    def write_scalars(self, step: int, values: dict[str, float]) -> None:
        if not self.enabled:
            return
        for k, v in values.items():
            if v is None or not np.isfinite(v):
                continue
            self.tb.add_scalar(k, v, step)
            self._csv.writerow([step, k, f"{v:.6g}"])

    def flush_scalars(self, step: int) -> dict[str, float]:
        if not self.enabled or not self._sums:
            return {}
        names = list(self._sums)
        vals = torch.stack([self._sums[n].reshape(()).to(self._sums[names[0]].device) for n in names]).cpu().tolist()
        out = {n: v / self._counts[n] for n, v in zip(names, vals)}
        self._sums.clear()
        self._counts.clear()
        self.write_scalars(step, out)
        self._csv_file.flush()
        return out

    # ------------------------------------------------------------------ 区間の集計

    def add_table(self, name: str, value: Tensor) -> None:
        if not self.enabled:
            return
        v = value.detach()
        if name in self._tables:
            self._tables[name] += v
        else:
            self._tables[name] = v.clone()

    def flush_window(self, step: int) -> dict[str, np.ndarray]:
        if not self.enabled or not self._tables:
            return {}
        out = {k: v.cpu().numpy() for k, v in self._tables.items()}
        self._tables.clear()
        for k, v in out.items():
            self._history.setdefault(k, []).append(v)
        self._steps.append(step)
        return out

    def save_history(self) -> None:
        if not self.enabled or not self._steps:
            return
        arrays = {"step": np.asarray(self._steps)}
        for k, vs in self._history.items():
            if len(vs) == len(self._steps):
                arrays[k] = np.stack(vs)
        tmp = self.run_dir / "routing.npz.part"
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, self.run_dir / "routing.npz")

    def add_image(self, tag: str, img: np.ndarray, step: int) -> None:
        if self.enabled:
            self.tb.add_image(tag, img, step, dataformats="HWC")

    def close(self) -> None:
        if self.enabled:
            self.save_history()
            self.tb.close()
            self._csv_file.close()
