"""2 つの課題の学習と結果のまとめ．

- 症例の分類: 分割 k（1〜5）をテスト用，k+1 を検証用，残りを学習用として，乱数の種ごとに ABMIL を学習する．
  出力は ``results/cls/<タグ>/fold<k>_seed<s>.parquet``（症例 ID，正解，クラスごとの確率，注意の重み）と ``log.json``．
- 数の回帰: 同じ分け方で，乱数の種ごとにヘッドを学習する（数が空の領域は使わない）．出力は ``results/count/<タグ>/fold<k>_seed<s>.parquet``
  （症例 ID，領域の番号，種類ごとの正解と予測）と ``log.json``．
- まとめ: 種ごとに全症例の値を出し，種の平均を報告する．区間は症例を単位にしたブートストラップ（``pathssl.bench.metrics``）．
  ``results/summary.csv``（タグ，課題，指標，値，区間，数）と，症例の分類の層ごとの値 ``results/cls_breakdown.csv``．
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pathssl.bench import metrics as M
from pathssl.bench.abmil import AbmilSettings, train_abmil
from pathssl.bench.cases import N_FOLDS, fold_roles
from pathssl.bench.counting import CountSettings, train_count_head


def class_index(labels: pd.Series, classes: list[str] | None) -> tuple[np.ndarray, list[str]]:
    names = list(classes) if classes else sorted(labels.astype(str).unique())
    pos = {c: i for i, c in enumerate(names)}
    unknown = set(labels.astype(str)) - set(pos)
    if unknown:
        raise ValueError(f"classes にないラベル: {sorted(unknown)}")
    return labels.astype(str).map(pos).to_numpy(), names


def run_cls(cases: pd.DataFrame, case_ids: list[str], feat: torch.Tensor, out_dir: Path, classes: list[str] | None,
            seeds=range(5), settings: AbmilSettings = AbmilSettings(), device="cpu", log=print) -> None:
    c = cases.set_index("case_id").loc[case_ids]
    y, names = class_index(c.label, classes)
    fold = c.cls_fold.to_numpy()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs = {}
    for k in range(1, N_FOLDS + 1):
        tr, va, te = fold_roles(fold, k)
        for s in seeds:
            r = train_abmil(feat[tr], torch.from_numpy(y[tr]), feat[va], torch.from_numpy(y[va]), feat[te], len(names), s,
                            settings, device)
            df = pd.DataFrame({"case_id": np.asarray(case_ids)[te], "label": y[te]})
            for i, n in enumerate(names):
                df[f"p_{n}"] = r.probs[:, i]
            df["attention"] = list(r.attention.astype(np.float32))
            df.to_parquet(out_dir / f"fold{k}_seed{s}.parquet")
            logs[f"fold{k}_seed{s}"] = {"best_epoch": r.best_epoch, "history": r.history}
            log(f"分類 分割 {k} 種 {s}: 最良 {r.best_epoch} エポック，正解率 {M.accuracy(y[te], r.probs.argmax(1)):.3f}")
    (out_dir / "log.json").write_text(json.dumps({"classes": names, "settings": settings.__dict__, "runs": logs}))


def run_count(cases: pd.DataFrame, regions: pd.DataFrame, tokens: dict, targets: list[str], out_dir: Path, seeds=range(3),
              settings: CountSettings = CountSettings(), device="cpu", log=print) -> None:
    key = pd.MultiIndex.from_arrays([tokens["case_id"], tokens["index"]])
    reg = regions.set_index(["case_id", "index"]).loc[key]
    yv = reg[targets].to_numpy(np.float32)
    y = torch.tensor(np.nan_to_num(yv))
    fold = cases.set_index("case_id").cnt_fold.reindex(tokens["case_id"]).fillna(0).astype(int).to_numpy().copy()
    fold[~np.isfinite(yv).all(1)] = 0  # 数がない領域（ラベル作りで除いた症例）は使わない
    x = tokens["patch"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs = {}
    for k in range(1, N_FOLDS + 1):
        tr, va, te = fold_roles(fold, k)
        tr_i, va_i, te_i = (torch.from_numpy(np.flatnonzero(m)) for m in (tr, va, te))
        for s in seeds:
            r = train_count_head(x[tr_i], y[tr_i], x[va_i], y[va_i], x[te_i], s, settings, device)
            df = pd.DataFrame({"case_id": np.asarray(tokens["case_id"])[te], "index": tokens["index"][te]})
            for i, t in enumerate(targets):
                df[f"y_{t}"] = y[te_i, i].numpy()
                df[f"pred_{t}"] = r.pred[:, i]
                df[f"base_{t}"] = r.baseline[i]
            df.to_parquet(out_dir / f"fold{k}_seed{s}.parquet")
            logs[f"fold{k}_seed{s}"] = {"best_epoch": r.best_epoch, "history": r.history}
            main = M.normalized_mae(y[te_i].numpy(), r.pred, r.baseline)
            log(f"数 分割 {k} 種 {s}: 最良 {r.best_epoch} エポック，主な指標 {main:.3f}")
    (out_dir / "log.json").write_text(json.dumps({"targets": targets, "settings": settings.__dict__, "runs": logs}))


# --------------------------------------------------------------------------- まとめ


def _read_runs(d: Path) -> dict[int, pd.DataFrame]:
    """種ごとに 5 つの分割のテスト用の予測を合わせた表．"""
    by_seed: dict[int, list] = {}
    for p in sorted(Path(d).glob("fold*_seed*.parquet")):
        s = int(p.stem.split("_seed")[1])
        by_seed.setdefault(s, []).append(pd.read_parquet(p))
    return {s: pd.concat(v, ignore_index=True) for s, v in by_seed.items()}


def cls_case_values(d: Path) -> tuple[pd.DataFrame, list[str]]:
    """症例ごとの正解，種ごとの正誤の平均 c_i，確率の平均．"""
    runs = _read_runs(d)
    names = json.loads((Path(d) / "log.json").read_text())["classes"]
    pcols = [f"p_{n}" for n in names]
    parts = []
    for s, df in runs.items():
        df = df.set_index("case_id")
        parts.append(pd.DataFrame({"label": df.label, f"correct_{s}": df[pcols].to_numpy().argmax(1) == df.label}))
    out = pd.concat(parts, axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    out["c"] = out.filter(like="correct_").mean(axis=1)
    return out.sort_index(), names


def summarize(work: Path, pairs: list[tuple[str, str]] = (), case_strata: list[str] = ("scan_group", "area_group", "subgroup"),
              area_threshold: float = 20.0) -> pd.DataFrame:
    work = Path(work)
    cases = pd.read_parquet(work / "cases.parquet").set_index("case_id")
    rows, breakdown = [], []
    cls_vals: dict[str, pd.Series] = {}
    for d in sorted((work / "results" / "cls").glob("*/")):
        tag = d.name
        vals, names = cls_case_values(d)
        runs = _read_runs(d)
        accs, aucs = [], []
        conf = np.zeros((len(names), len(names)))
        for s, df in runs.items():
            p = df[[f"p_{n}" for n in names]].to_numpy()
            accs.append(M.accuracy(df.label, p.argmax(1)))
            aucs.append(M.auroc(df.label.to_numpy(), p))
            conf += M.confusion(df.label.to_numpy(), p.argmax(1), len(names))
        pd.DataFrame(conf / len(runs), index=names, columns=names).to_csv(d / "confusion.csv")
        idx = M.bootstrap_indices(len(vals))
        mean, lo, hi = M.bootstrap_ci(vals.c.to_numpy(), idx)
        rows += [{"tag": tag, "task": "cls", "metric": "accuracy", "value": float(np.mean(accs)), "lo": lo, "hi": hi,
                  "n": len(vals)},
                 {"tag": tag, "task": "cls", "metric": "auroc", "value": float(np.mean(aucs)), "n": len(vals)}]
        for ci, n in enumerate(names):
            m = vals.label == ci
            rows.append({"tag": tag, "task": "cls", "metric": f"accuracy_{n}", "value": float(vals.c[m].mean()),
                         "n": int(m.sum())})
        cls_vals[tag] = vals.c
        c = cases.reindex(vals.index)
        c = c.assign(area_group=np.where(c.tissue_mm2 < area_threshold, f"<{area_threshold:g}", f">={area_threshold:g}"))
        for col in case_strata:
            if col not in c:
                continue
            for g, sub in vals.groupby(c[col].to_numpy()):
                for ci, n in enumerate(names):
                    m = sub.label == ci
                    if m.any():
                        breakdown.append({"tag": tag, "stratum": col, "group": g, "class": n, "accuracy": float(sub.c[m].mean()),
                                          "n": int(m.sum())})
    for a, b in pairs:
        if a in cls_vals and b in cls_vals:
            common = cls_vals[a].index.intersection(cls_vals[b].index)
            diff = cls_vals[a].loc[common].to_numpy() - cls_vals[b].loc[common].to_numpy()
            mean, lo, hi = M.bootstrap_ci(diff, M.bootstrap_indices(len(common)))
            rows.append({"tag": f"{a}-{b}", "task": "cls", "metric": "accuracy_diff", "value": mean, "lo": lo, "hi": hi,
                         "n": len(common)})
    cnt_vals: dict[str, pd.DataFrame] = {}
    for d in sorted((work / "results" / "count").glob("*/")):
        tag = d.name
        targets = json.loads((d / "log.json").read_text())["targets"]
        runs = _read_runs(d)
        err = None
        mains, maes = [], []
        for s, df in runs.items():
            y = df[[f"y_{t}" for t in targets]].to_numpy()
            p = df[[f"pred_{t}" for t in targets]].to_numpy()
            base = df[[f"base_{t}" for t in targets]].to_numpy()
            ref = np.abs(y - base)
            mains.append(float(np.mean(np.abs(p - y).mean(0) / np.maximum(ref.mean(0), 1e-12))))
            maes.append(np.abs(p - y).mean(0))
            e = pd.DataFrame(np.abs(p - y) / np.maximum(ref.mean(0), 1e-12), columns=targets)
            e[["case_id", "index"]] = df[["case_id", "index"]].to_numpy()
            err = e if err is None else err.assign(**{t: err[t].to_numpy() + e[t].to_numpy() for t in targets})
        for t in targets:
            err[t] /= len(runs)
        # 領域ごとの誤差を種で平均し，症例の単位で抽出する（抽出した症例の領域をすべて使う）
        per_case = err.groupby("case_id")[targets].agg(["sum", "count"])
        sums = per_case.xs("sum", axis=1, level=1).to_numpy().sum(1) / len(targets)
        counts = per_case.xs("count", axis=1, level=1).to_numpy()[:, 0]
        idx = M.bootstrap_indices(len(per_case))
        boot = sums[idx].sum(1) / counts[idx].sum(1)
        rows.append({"tag": tag, "task": "count", "metric": "normalized_mae", "value": float(np.mean(mains)),
                     "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5)), "n": len(per_case)})
        for i, t in enumerate(targets):
            rows.append({"tag": tag, "task": "count", "metric": f"mae_{t}", "value": float(np.mean([m[i] for m in maes])),
                         "n": len(per_case)})
        cnt_vals[tag] = pd.DataFrame({"sum": sums, "count": counts}, index=per_case.index)
    for a, b in pairs:
        if a in cnt_vals and b in cnt_vals:
            common = cnt_vals[a].index.intersection(cnt_vals[b].index)
            A, B = cnt_vals[a].loc[common], cnt_vals[b].loc[common]
            idx = M.bootstrap_indices(len(common))
            n = A["count"].to_numpy()
            boot = (A["sum"].to_numpy()[idx].sum(1) - B["sum"].to_numpy()[idx].sum(1)) / n[idx].sum(1)
            rows.append({"tag": f"{a}-{b}", "task": "count", "metric": "normalized_mae_diff",
                         "value": float((A["sum"].sum() - B["sum"].sum()) / n.sum()),
                         "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5)), "n": len(common)})
    out = pd.DataFrame(rows)
    (work / "results").mkdir(parents=True, exist_ok=True)
    out.to_csv(work / "results" / "summary.csv", index=False)
    pd.DataFrame(breakdown).to_csv(work / "results" / "cls_breakdown.csv", index=False)
    from pathssl.eval.results import summary_rows, write_results
    from pathssl.provenance import code_commit

    # 同じ値を結果の形（pathssl.eval.results）でも書く
    write_results(work / "results" / "results.jsonl", summary_rows(out, commit=code_commit()), append=False)
    return out
