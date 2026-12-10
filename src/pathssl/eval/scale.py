"""倍率による特徴の違いの指標．ホールドアウトの特徴（``features`` の出力）と，親と子の組の特徴（``scale-pairs`` の出力）から
CPU で計算する．

- 特徴の種類（``features.FEATURE_KEYS``．``cls`` は readout，``patch`` はパッチのトークンの平均）ごとに計算する．
  Recurrent Depth のモデルは最初の反復回数（``iters`` の先頭）の特徴を使う．
- 区間は，スライドを単位としたブートストラップ（復元抽出）の 2.5〜97.5 パーセント点．k 近傍法の予測は全スライドで一度だけ
  求め，ブートストラップではスライドごとの (正解, 予測) の組を選び直す（候補の集合ごと選び直すと，同じスライドの写しが互いに
  候補から外れて候補が減り，正解率が下に偏るため）．比と差は同じ選び直しの中で求める．k 近傍法の規則は
  ``metrics.knn_balanced_accuracy`` と同じ（コサイン類似度，同じ患者を候補から除く，balanced accuracy）．当てるのはがん種．

指標:

- (1) ``mag_r2``: 4 倍率がそろうスライドのタイルの特徴（L2 で正規化）について，スライドの平均を引いたばらつきのうち，
  倍率ごとの平均の違い（倍率の効果はスライドによらず共通）で説明できる割合の調整済み R²（``r2`` は調整の前）．
  ``routing.within_r2``（``common=True``）と ``routing.adjusted_within_r2`` と同じ値を，(スライド, 倍率) ごとの和から計算する．
- (2) ``cross_knn``，``cross_retention``: 4 倍率がそろうスライドの，倍率ごとのスライドの平均の特徴（タイルの特徴をそのまま
  平均したもの．``report`` の ``knn_project`` と同じ）で，倍率 A（``gallery``）の
  特徴を候補，倍率 B（``query``）の特徴を問いにした k 近傍の正解率と，それを B の候補で B を当てた正解率で割った保持率．
  ``centered`` では，倍率ごとに全スライドの平均を引いてから同じことをする．
- (3) ``parent_vs_neighbor``: 子のタイルの特徴が，親と隣のどちらに cos で近いか．親の方が近い組の割合（同じ値は半分と数える．
  偶然なら 0.5）．``cos_parent``，``cos_neighbor`` は cos の平均．
- (4) ``combo_gain``: 4 倍率とも枚数がそろう（全部で選んだ数，既定 64 枚）スライドのタイルを，倍率ごとに半分ずつに分け
  （スライドと倍率から決まる種で分ける），(a) 倍率 A の半分の平均と倍率 B の半分の平均を連結したもの，(b) 倍率 A の半分の平均と
  A の残りの半分の平均を連結したもの，の k 近傍の正解率の差 (a) − (b)（``acc_combo``，``acc_same`` はそれぞれの値）．連結する前に
  それぞれを L2 で正規化するので，連結の cos は 2 つの cos の平均．
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import reduce

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from pathssl.eval.features import FEATURE_KEYS
from pathssl.eval.metrics import balanced_accuracy, knn_vote
from pathssl.eval.pairs import PAIR_ROLES
from pathssl.train.data import MAG_NAMES, MAGCODES


def boot_indices(n: int, n_boot: int, seed: int = 0) -> np.ndarray:
    """スライドの復元抽出 (n_boot, n)．"""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n)) if n else np.zeros((n_boot, 0), dtype=np.int64)


def interval(values: Sequence[float]) -> tuple[float, float]:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def _ratio(a: float, b: float) -> float:
    return a / b if b and np.isfinite(b) else float("nan")


def tile_features(h: dict, kind: str) -> dict[str, tuple[np.ndarray, Tensor]] | None:
    """``features`` の出力から，倍率ごとの (タイルのスライドの番号，特徴 (N, D) float32)．その種類がなければ None．"""
    key = FEATURE_KEYS[kind][0]
    r = h["iters"][0]
    out = {}
    for m in MAGCODES:
        t = h["tiles"].get(m)
        if t is None or key not in t:
            return None
        out[m] = (np.asarray(t["slide"]), t[key][r].float())
    return out


def align(tiles: dict[str, tuple[np.ndarray, Tensor]]) -> tuple[np.ndarray, list[np.ndarray], list[Tensor]]:
    """4 倍率がそろうスライドの番号（昇順）と，倍率ごとの，そのスライドのタイルの位置（スライドの並びの中）と特徴．"""
    common = reduce(np.intersect1d, [np.unique(tiles[m][0]) for m in MAGCODES])
    pos, feat = [], []
    for m in MAGCODES:
        s, f = tiles[m]
        keep = np.isin(s, common)
        pos.append(np.searchsorted(common, s[keep]))
        feat.append(f[torch.from_numpy(keep)])
    return common, pos, feat


# --------------------------------------------------------------------------- (1) 倍率で説明できるばらつき


def mag_sums(pos: list[np.ndarray], feat: list[Tensor], n_slides: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(スライド, 倍率) ごとのタイルの数 (S, M) と特徴の和 (S, M, D)，スライドごとの特徴の二乗和 (S,)．"""
    d = feat[0].shape[1]
    n = np.zeros((n_slides, len(pos)))
    s = np.zeros((n_slides, len(pos), d))
    q = np.zeros(n_slides)
    for mi, (p, f) in enumerate(zip(pos, feat)):
        f = f.double()
        s[:, mi] = torch.zeros(n_slides, d, dtype=torch.float64).index_add_(0, torch.from_numpy(p), f).numpy()
        n[:, mi] = np.bincount(p, minlength=n_slides)
        q += np.bincount(p, weights=(f ** 2).sum(1).numpy(), minlength=n_slides)
    return n, s, q


def mag_r2(n: np.ndarray, s: np.ndarray, q: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float]:
    """``mag_sums`` の和から (R², 調整済み R²)．``w`` はスライドの重み（ブートストラップで選ばれた回数）．

    説明変数は倍率のダミー変数（最初の倍率を除く）からスライドごとの平均を引いたもので，正規方程式の X'X と X'Y を
    (スライド, 倍率) ごとの数と和から作る．調整は 1 - (1 - R²)(n - S)/(n - S - p)（p は X'X の階数）．
    """
    w = np.ones(len(n)) if w is None else np.asarray(w, dtype=np.float64)
    use = w > 0
    n, s, q, w = n[use], s[use], q[use], w[use]
    ns, ss = n.sum(1), s.sum(1)
    tot = float((w * (q - (ss ** 2).sum(1) / ns)).sum())
    if tot <= 0:
        return float("nan"), float("nan")
    nm, sm = n[:, 1:], s[:, 1:]
    xtx = np.diag((w[:, None] * nm).sum(0)) - np.einsum("s,sm,sk->mk", w / ns, nm, nm)
    xty = np.einsum("s,smd->md", w, sm) - np.einsum("s,sm,sd->md", w / ns, nm, ss)
    beta = np.linalg.lstsq(xtx, xty, rcond=None)[0]
    r2 = float((beta * (xtx @ beta)).sum()) / tot
    n_tot, n_strata = float((w * ns).sum()), float(w.sum())
    resid = n_tot - n_strata - int(np.linalg.matrix_rank(xtx))
    adj = 1 - (1 - r2) * (n_tot - n_strata) / resid if resid > 0 else float("nan")
    return r2, adj


# --------------------------------------------------------------------------- k 近傍法（類似度の行列から）


def knn_pred_sim(sim: Tensor, labels: Tensor, patients: Tensor, k: int, n_cls: int) -> np.ndarray:
    """問いと候補が同じスライドの並びのときの，類似度の行列 (問い, 候補) からの k 近傍の予測（候補がなければ -1）．"""
    bad = patients.view(-1, 1) == patients.view(1, -1)
    return knn_vote(sim.masked_fill(bad, float("-inf")), labels, k, n_cls).numpy()


def bacc(y: np.ndarray, pred: np.ndarray) -> float:
    keep = pred >= 0
    return balanced_accuracy(y[keep], pred[keep])


def slide_means(pos: list[np.ndarray], feat: list[Tensor], n_slides: int) -> list[Tensor]:
    out = []
    for p, f in zip(pos, feat):
        pt = torch.from_numpy(p)
        acc = torch.zeros(n_slides, f.shape[1]).index_add_(0, pt, f)
        out.append(acc / torch.bincount(pt, minlength=n_slides).clamp_min(1).view(-1, 1).float())
    return out


def half_means(slides: np.ndarray, pos: list[np.ndarray], feat: list[Tensor], seed: int = 0
               ) -> tuple[np.ndarray, list[tuple[Tensor, Tensor]]]:
    """4 倍率とも枚数がそろう（全部で最大の数）スライドの位置と，倍率ごとのタイルを半分ずつに分けた平均の組．"""
    counts = np.stack([np.bincount(p, minlength=len(slides)) for p in pos], 1)
    full = np.flatnonzero((counts == counts.max()).all(1)) if counts.size else np.zeros(0, dtype=np.int64)
    out = []
    for mi, (p, f) in enumerate(zip(pos, feat)):
        order = np.argsort(p, kind="stable")
        bounds = np.searchsorted(p[order], np.arange(len(slides) + 1))
        half = np.full(len(p), -1)
        for j, s in enumerate(full):
            rows = order[bounds[s]:bounds[s + 1]]
            rng = np.random.default_rng([seed, mi, int(slides[s])])
            perm = rows[rng.permutation(len(rows))]
            half[perm[: len(rows) // 2]] = 2 * j
            half[perm[len(rows) // 2:]] = 2 * j + 1
        sel = half >= 0
        g = torch.from_numpy(half[sel])
        acc = torch.zeros(2 * len(full), f.shape[1]).index_add_(0, g, f[torch.from_numpy(sel)])
        acc /= torch.bincount(g, minlength=2 * len(full)).clamp_min(1).view(-1, 1).float()
        out.append((F.normalize(acc[0::2], dim=-1), F.normalize(acc[1::2], dim=-1)))
    return full, out


# --------------------------------------------------------------------------- 指標


def _mag_rows(kind: str, slides: np.ndarray, pos: list[np.ndarray], feat: list[Tensor],
              boots: np.ndarray) -> list[dict]:
    n, s, q = mag_sums(pos, [F.normalize(f, dim=-1) for f in feat], len(slides))
    r2, adj = mag_r2(n, s, q)
    vals = [mag_r2(n, s, q, np.bincount(b, minlength=len(slides)))[1] for b in boots]
    lo, hi = interval(vals)
    return [{"metric": "mag_r2", "kind": kind, "value": adj, "lo": lo, "hi": hi, "r2": r2, "n_slides": len(slides),
             "n_tiles": int(n.sum())}]


def _cross_rows(kind: str, slides: np.ndarray, pos: list[np.ndarray], feat: list[Tensor], labels: Tensor,
                patients: Tensor, k: int, n_cls: int, boots: np.ndarray) -> list[dict]:
    means = slide_means(pos, feat, len(slides))
    y = labels.numpy()
    rows = []
    nm = len(MAGCODES)
    for centered in (False, True):
        z = [F.normalize(m - m.mean(0) if centered else m, dim=-1) for m in means]
        # (候補 a, 問い b) の予測．類似度の行列は (問い b, 候補 a)
        pred = {(a, b): knn_pred_sim(z[b] @ z[a].T, labels, patients, k, n_cls) for a in range(nm) for b in range(nm)}
        acc = {key: bacc(y, p) for key, p in pred.items()}
        boot = {key: [bacc(y[bi], p[bi]) for bi in boots] for key, p in pred.items()}
        for (a, b) in pred:
            common = {"kind": kind, "centered": centered, "gallery": MAG_NAMES[a], "query": MAG_NAMES[b],
                      "n_slides": len(slides)}
            lo, hi = interval(boot[(a, b)])
            rows.append({"metric": "cross_knn", **common, "value": acc[(a, b)], "lo": lo, "hi": hi})
            lo, hi = interval([_ratio(u, v) for u, v in zip(boot[(a, b)], boot[(b, b)])])
            rows.append({"metric": "cross_retention", **common, "value": _ratio(acc[(a, b)], acc[(b, b)]), "lo": lo,
                         "hi": hi})
    return rows


def _combo_rows(kind: str, slides: np.ndarray, pos: list[np.ndarray], feat: list[Tensor], labels_all: np.ndarray,
                patients_all: np.ndarray, k: int, n_cls: int, n_boot: int, seed: int) -> list[dict]:
    full, halves = half_means(slides, pos, feat, seed)
    if len(full) < 2:
        return []
    s = slides[full]
    labels, patients = torch.from_numpy(labels_all[s]), torch.from_numpy(patients_all[s])
    c = [(h0 @ h0.T, h1 @ h1.T) for h0, h1 in halves]
    nm = len(MAGCODES)
    sims = {("same", a): (c[a][0] + c[a][1]) / 2 for a in range(nm)}
    sims.update({("combo", a, b): (c[a][0] + c[b][0]) / 2 for a in range(nm) for b in range(a + 1, nm)})
    y = labels.numpy()
    pred = {key: knn_pred_sim(sim, labels, patients, k, n_cls) for key, sim in sims.items()}
    acc = {key: bacc(y, p) for key, p in pred.items()}
    boots = boot_indices(len(full), n_boot, seed)
    boot = {key: np.array([bacc(y[bi], p[bi]) for bi in boots]) for key, p in pred.items()}
    rows = []
    for a in range(nm):
        for b in range(nm):
            if a == b:
                continue
            ck = ("combo", min(a, b), max(a, b))
            lo, hi = interval(boot[ck] - boot[("same", a)])
            rows.append({"metric": "combo_gain", "kind": kind, "mag_a": MAG_NAMES[a], "mag_b": MAG_NAMES[b],
                         "value": acc[ck] - acc[("same", a)], "lo": lo, "hi": hi, "acc_combo": acc[ck],
                         "acc_same": acc[("same", a)], "n_slides": len(full)})
    return rows


def parent_neighbor_rows(pr: dict, kinds: Sequence[str] | None = None, n_boot: int = 1000, seed: int = 0) -> list[dict]:
    """(3) 親と隣．``pr`` は ``scale-pairs`` の出力．"""
    p = pr["pairs"]
    rows = []
    for kind, f in pr["feat"].items():
        if kinds is not None and kind not in kinds:
            continue
        c, par, nb = (F.normalize(f[r].float(), dim=-1) for r in PAIR_ROLES)
        sp, sn = (c * par).sum(1).numpy(), (c * nb).sum(1).numpy()
        win = (sp > sn) + 0.5 * (sp == sn)
        for cm, pm in sorted(set(zip(p["child_mag"].tolist(), p["parent_mag"].tolist()))):
            sel = (p["child_mag"] == cm) & (p["parent_mag"] == pm)
            u, inv = np.unique(p["slide"][sel], return_inverse=True)
            wins = np.bincount(inv, weights=win[sel], minlength=len(u))
            cnt = np.bincount(inv, minlength=len(u)).astype(np.float64)
            vals = []
            for bi in boot_indices(len(u), n_boot, seed):
                w = np.bincount(bi, minlength=len(u))
                vals.append(float((w * wins).sum() / (w * cnt).sum()))
            lo, hi = interval(vals)
            rows.append({"metric": "parent_vs_neighbor", "kind": kind, "child": MAG_NAMES[cm], "parent": MAG_NAMES[pm],
                         "value": float(win[sel].mean()), "lo": lo, "hi": hi, "n_pairs": int(sel.sum()),
                         "n_slides": len(u), "cos_parent": float(sp[sel].mean()),
                         "cos_neighbor": float(sn[sel].mean())})
    return rows


def scale_report(holdout: dict | None, pairs: dict | None, labels: np.ndarray, patients: np.ndarray,
                 kinds: Sequence[str] | None = None, k: int = 20, n_boot: int = 1000, seed: int = 0,
                 log: Callable[[str], None] | None = None) -> list[dict]:
    """4 つの指標の行．``labels``（がん種）と ``patients`` はスライドの番号で引く配列（``SlideTable``）．"""
    labels = np.asarray(labels, dtype=np.int64)
    patients = np.asarray(patients, dtype=np.int64)
    n_cls = int(labels.max()) + 1
    rows: list[dict] = []
    if holdout is not None:
        for kind in FEATURE_KEYS:
            if kinds is not None and kind not in kinds:
                continue
            tiles = tile_features(holdout, kind)
            if tiles is None:
                continue
            slides, pos, feat = align(tiles)
            if len(slides) < 2:
                continue
            boots = boot_indices(len(slides), n_boot, seed)
            rows += _mag_rows(kind, slides, pos, feat, boots)
            if log:
                log(f"{kind}: (1) {rows[-1]['value']:.4f}（{len(slides)} スライド）")
            y, pt = torch.from_numpy(labels[slides]), torch.from_numpy(patients[slides])
            rows += _cross_rows(kind, slides, pos, feat, y, pt, k, n_cls, boots)
            if log:
                log(f"{kind}: (2) 済み")
            rows += _combo_rows(kind, slides, pos, feat, labels, patients, k, n_cls, n_boot, seed)
            if log:
                log(f"{kind}: (4) 済み")
    if pairs is not None:
        rows += parent_neighbor_rows(pairs, kinds, n_boot, seed)
    return rows


def format_tables(rows: list[dict]) -> str:
    """行から読みやすい表（文字列）を作る．"""
    lines = []
    kinds = sorted({r["kind"] for r in rows})
    for kind in kinds:
        rk = [r for r in rows if r["kind"] == kind]
        for r in rk:
            if r["metric"] == "mag_r2":
                lines.append(f"[{kind}] (1) 倍率で説明できるばらつき（調整済み R²）: {r['value']:.4f} "
                             f"[{r['lo']:.4f}, {r['hi']:.4f}]（{r['n_slides']} スライド）")
        for centered in (False, True):
            ret = {(r["gallery"], r["query"]): r for r in rk if r["metric"] == "cross_retention"
                   and r["centered"] == centered}
            acc = {(r["gallery"], r["query"]): r for r in rk if r["metric"] == "cross_knn"
                   and r["centered"] == centered}
            if not ret:
                continue
            lines.append(f"[{kind}] (2) 保持率{'（倍率ごとの平均を引く）' if centered else ''}: 行が候補，列が問い"
                         f"（対角は正解率）")
            lines.append("      " + "".join(f"{q:>8}" for q in MAG_NAMES))
            for g in MAG_NAMES:
                cells = [acc[(g, q)]["value"] if g == q else ret[(g, q)]["value"] for q in MAG_NAMES]
                lines.append(f"{g:>6}" + "".join(f"{v:8.3f}" for v in cells))
        for r in rk:
            if r["metric"] == "parent_vs_neighbor":
                lines.append(f"[{kind}] (3) 子 {r['child']} が親 {r['parent']} に近い割合: {r['value']:.4f} "
                             f"[{r['lo']:.4f}, {r['hi']:.4f}]（{r['n_pairs']} 組）")
        gain = {(r["mag_a"], r["mag_b"]): r["value"] for r in rk if r["metric"] == "combo_gain"}
        if gain:
            lines.append(f"[{kind}] (4) 上積み (a) - (b): 行が A，列が B")
            lines.append("      " + "".join(f"{q:>8}" for q in MAG_NAMES))
            for a in MAG_NAMES:
                lines.append(f"{a:>6}" + "".join("       -" if a == b else f"{gain[(a, b)]:8.3f}" for b in MAG_NAMES))
    return "\n".join(lines)
