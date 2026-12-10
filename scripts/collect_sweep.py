#!/usr/bin/env python
"""CAPI 型の探索（``configs/train/sweep/``）の学習の記録を集め，学習ごとの一覧と推移の表（CSV）を書く．

    python scripts/collect_sweep.py --runs <学習の出力の置き場> [<置き場> ...] --out <出力の置き場> \\
        [--configs configs/train/sweep] [--base configs/train/base.yaml]

- 学習の一覧は ``--configs`` の yaml（``--base`` に重ねて読む）．学習の出力は ``<置き場>/<名前>/``（``scalars.csv`` と
  ``ckpt/teacher_*.pt``）．同じ名前が複数の置き場にあれば，``scalars.csv`` の新しい方を使う．
- 状態: 最後の teacher（ceil(total_samples / batch) × batch サンプル）があれば「済み」，``scalars.csv`` が ``--active-min`` 分
  （既定 30）以内に書かれていれば「学習中」，それ以外で出力があれば「止まっている」，出力がなければ「待ち」．

出力（``--out``）:

  runs.csv     run,K,Tt,Ts,mask,mask_ratio,block,seed,batch,total_samples,status,samples_m,img_per_s,updated,
               last_<指標>（指標ごとの最後の値）
  history.csv  run,samples_m,metric,value．評価の指標は記録の時点ごと，損失などは 1M サンプルごとの平均

指標: ``knn``（4 つの倍率の ``probe/knn_project`` の平均），``segpath``（SegPath の 8 課題の Dice の平均），``seg_<課題>``，
``seg_tissue``・``seg_cell``（組織の 4 課題・細胞の 4 課題の平均），``nuclei``（細胞核の種類の macro F1），``subtype``（症例の
ラベルの k 近傍），``loss``，``clusters``，``posmi``，``xcos``，``imgs``（1 秒の枚数）．
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

KNN = [f"probe/knn_project/{m}" for m in ("5x", "10x", "20x", "40x")]
EVAL = {"probe_extra/segpath_mean/dice": "segpath", "probe_nuclei/macro_f1": "nuclei",
        "probe_label/subtype3_case/r224": "subtype"}
SEG_GROUPS = {"seg_tissue": ("epithelium", "smooth", "endothelium", "rbc"),
              "seg_cell": ("leukocyte", "lymphocyte", "plasma", "myeloid")}
SEG = {f"probe_extra/segpath_{t}/dice": t for ts in SEG_GROUPS.values() for t in ts}
EVAL.update({tag: f"seg_{t}" for tag, t in SEG.items()})
DENSE = {"loss/jepa": "loss", "collapse/clusters_used": "clusters", "collapse/pos_mi_excess_frac": "posmi",
         "collapse/cross_image_cos": "xcos", "speed/img_per_s": "imgs"}
METRICS = ["knn", "segpath", *SEG_GROUPS, *(f"seg_{t}" for ts in SEG_GROUPS.values() for t in ts), "nuclei", "subtype",
           "loss", "clusters", "posmi", "xcos", "imgs"]


def read_scalars(path: Path, batch: int) -> tuple[list[tuple[float, str, float]], int]:
    """(行 (サンプル数 M，指標，値) の列，最後のステップ)．評価は記録の時点ごと，DENSE は 1M ごとの平均．"""
    knn: dict[int, dict[str, float]] = defaultdict(dict)
    seg: dict[float, dict[str, float]] = defaultdict(dict)
    dense: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0.0, 0])
    rows: list[tuple[float, str, float]] = []
    last = 0
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if len(row) < 3 or not row[0].isdigit():
                continue
            step, tag = int(row[0]), row[1]
            try:
                v = float(row[2])
            except ValueError:
                continue
            if not math.isfinite(v):
                continue
            last = max(last, step)
            s = round(step * batch / 1e6, 3)
            if tag in KNN:
                knn[step][tag] = v
            elif tag in EVAL:
                rows.append((s, EVAL[tag], v))
                if tag in SEG:
                    seg[s][SEG[tag]] = v
            elif tag in DENSE:
                d = dense[(DENSE[tag], math.floor(step * batch / 1e6))]
                d[0] += v
                d[1] += 1
    for s, d in seg.items():
        for name, ts in SEG_GROUPS.items():
            if all(t in d for t in ts):
                rows.append((s, name, sum(d[t] for t in ts) / len(ts)))
    for step, d in knn.items():
        if len(d) == len(KNN):
            rows.append((round(step * batch / 1e6, 3), "knn", sum(d.values()) / len(d)))
    for (name, b), (tot, n) in dense.items():
        rows.append((b + 0.5, name, tot / n))
    return sorted(rows), last


def sweep_runs(configs: Path, base: Path) -> dict[str, dict]:
    """探索の設定（name → 一覧の値）．"""
    os.environ.setdefault("PATHSSL_NO_LOCAL_CONFIG", "1")  # 実行環境ごとの設定（paths）は読まない
    from pathssl.train.config import load_train_config

    out = {}
    for p in sorted(configs.glob("*.yaml")):
        cfg = load_train_config([p], base=base)
        ca, mask, o = cfg.get("ca") or {}, cfg.get("mask") or {}, cfg["optim"]
        batch = int(o["batch_size"])
        out[cfg["name"]] = {"K": ca.get("n_clusters"), "Tt": ca.get("temp_teacher"), "Ts": ca.get("temp_student"),
                            "mask": mask.get("kind"), "mask_ratio": mask.get("mask_ratio"),
                            "block": mask.get("block_size", ""), "seed": cfg.get("seed", 0), "batch": batch,
                            "total_samples": int(o["total_samples"]),
                            "final": math.ceil(int(o["total_samples"]) / batch) * batch}
    return out


def find_run(roots: list[Path], name: str) -> Path | None:
    """``scalars.csv`` の新しい方の出力（無ければ，出力のディレクトリだけでもあるもの）．"""
    found = [r / name for r in roots if (r / name / "scalars.csv").is_file()]
    if found:
        return max(found, key=lambda d: (d / "scalars.csv").stat().st_mtime)
    return next((r / name for r in roots if (r / name).is_dir()), None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="学習の出力の置き場（<置き場>/<名前>/）")
    ap.add_argument("--out", type=Path, required=True, help="runs.csv と history.csv の置き場")
    ap.add_argument("--configs", type=Path, default=REPO / "configs" / "train" / "sweep")
    ap.add_argument("--base", type=Path, default=REPO / "configs" / "train" / "base.yaml")
    ap.add_argument("--active-min", type=float, default=30.0, help="この分数以内に記録が書かれていれば学習中とみなす")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    now = time.time()
    runs, hist = [], []
    for name, meta in sweep_runs(a.configs, a.base).items():
        r = {"run": name, **{k: v for k, v in meta.items() if k != "final"}, "status": "待ち", "samples_m": 0.0,
             "img_per_s": "", "updated": ""}
        d = find_run(a.runs, name)
        if d is not None:
            sc = d / "scalars.csv"
            final = (d / "ckpt" / f"teacher_{meta['final']:09d}.pt").is_file()
            if sc.is_file():
                rows, last = read_scalars(sc, meta["batch"])
                mtime = sc.stat().st_mtime
                imgs = [v for _, m, v in rows if m == "imgs"]
                r.update(samples_m=round(last * meta["batch"] / 1e6, 2), img_per_s=round(imgs[-1]) if imgs else "",
                         updated=time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime)),
                         status="済み" if final else ("学習中" if now - mtime < a.active_min * 60 else "止まっている"))
                lastv = {}
                for s, m, v in rows:
                    lastv[m] = v
                    hist.append((name, s, m, round(v, 6)))
                r.update({f"last_{m}": round(lastv[m], 6) for m in METRICS if m in lastv})
            else:
                r["status"] = "済み" if final else "止まっている"
        runs.append(r)

    cols = ["run", "K", "Tt", "Ts", "mask", "mask_ratio", "block", "seed", "batch", "total_samples", "status", "samples_m",
            "img_per_s", "updated", *(f"last_{m}" for m in METRICS)]
    with open(a.out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in runs:
            w.writerow({c: r.get(c, "") for c in cols})
    with open(a.out / "history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "samples_m", "metric", "value"])
        w.writerows(hist)
    n = {s: sum(r["status"] == s for r in runs) for s in ("済み", "学習中", "止まっている", "待ち")}
    print(f"runs {len(runs)}（{n}），history {len(hist)} 行 → {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
