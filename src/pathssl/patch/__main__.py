"""``pathssl-patch <サブコマンド>``（``python -m pathssl.patch`` でも同じ）．

- ``nuclei-prepare``: 細胞核の種類の画像，使う核，輪郭の中の画素をまとめる（``paths.nuclei_data``）．
- ``nuclei``: モデルごとに，細胞核の種類の分類を組ごとの交差検証で測る（``paths.out/nucleus_types/<モデル>/``）．
- ``nuclei-summary``: モデルを並べた表（``paths.out/nucleus_types/summary.csv``）．
- ``nuclei-layers``: 核ごとの切り出しの全ブロックの出力を書く（``paths.nuclei_layers/<モデル>/``）．
- ``nuclei-head``: 全ブロックの出力を読む Transformer のヘッドを組ごとに学習する（``--fold`` の組だけ．``<名前>/parts/``）．
- ``nuclei-head-merge``: 組ごとの結果をまとめる（``paths.out/nucleus_types/<名前>/``）．
- ``segpath-cut``: SegPath の圧縮ファイルから使う画像を切り分ける（``paths.segpath_tiles/<課題>/``）．
- ``segpath``: モデルごとに SegPath の課題を測る（``paths.out/segpath/<モデル>/``）．
- ``segpath-bound``: 上限の目安（``paths.out/segpath/bound<格子>/``）．
- ``segpath-summary``: 課題 × モデルの表と，スライドを単位にしたブートストラップの区間（``paths.out/segpath/``）．
- ``segpath-mini``: 学習の中で回す 1 つの課題の小さい組（``pathssl.train.label_probe.SegPathProbe``）を 1 つの .pt にまとめる（``--out``）．
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pathssl.bench.config import need
from pathssl.train.config import load_layered_config


def _log(msg: str) -> None:
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def _code_commit() -> str:
    root = Path(__file__).resolve().parents[3]
    if (root / "COMMIT").is_file():
        return (root / "COMMIT").read_text().strip()
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def _hf_env(cfg: dict) -> None:
    cache = (cfg.get("paths") or {}).get("hf_cache")
    if cache:
        os.environ["HF_HUB_CACHE"] = str(Path(cache).expanduser())
        os.environ["HF_HUB_OFFLINE"] = "1"


def _entries(cfg: dict, names: list[str] | None) -> list[dict]:
    entries = cfg.get("models") or []
    if names:
        entries = [e for e in entries if e["name"] in names]
        missing = set(names) - {e["name"] for e in entries}
        if missing:
            raise SystemExit(f"models にない: {sorted(missing)}")
    if not entries:
        raise SystemExit("評価するモデルがない（設定の models）")
    return entries


def _cs(cfg: dict) -> list[float]:
    from pathssl.patch.probe import c_grid

    p = cfg["probe"]
    return c_grid(float(p["c_min"]), float(p["c_max"]), int(p["n_c"]))


def cmd_nuclei_prepare(args, cfg) -> int:
    from pathssl.patch.nucleus_types import prepare

    p = need(cfg, "nuclei_table", "nuclei_json", "nuclei_images", "nuclei_data")
    n = cfg["nuclei"]
    if not n.get("classes"):
        raise SystemExit("nuclei.classes を与える")
    data = prepare(p["nuclei_table"], p["nuclei_json"], p["nuclei_images"], n["classes"], n.get("columns"),
                   n.get("json_suffix", ""), n.get("image_suffix", ".tif"), log=_log)
    p["nuclei_data"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, p["nuclei_data"])
    _log(f"{p['nuclei_data']}")
    return 0


def _check_nuclei(data: dict, folds: list, expect: dict | None) -> None:
    nuc = pd.DataFrame(data["nuclei"])
    per_fold = [int(nuc.case.isin(f).sum()) for f in folds]
    flat = [c for f in folds for c in f]
    if len(flat) != len(set(flat)):
        raise SystemExit("同じ症例が 2 つ以上の組にある")
    missing = set(flat) - set(nuc.case)
    if missing:
        raise SystemExit(f"組の症例に使う核がない: {sorted(missing)}")
    _log(f"使う核 {len(nuc)}，組ごとの評価用 {per_fold}，どの組にもない症例 {sorted(set(nuc.case) - set(flat))}")
    if expect:
        if "total" in expect and int(expect["total"]) != len(nuc):
            raise SystemExit(f"使う核の数が {len(nuc)}（確かめる数 {expect['total']}）")
        if "folds" in expect and list(map(int, expect["folds"])) != per_fold:
            raise SystemExit(f"組ごとの評価用の核が {per_fold}（確かめる数 {expect['folds']}）")


def cmd_nuclei(args, cfg) -> int:
    from pathssl.bench.encoders import load_encoders
    from pathssl.patch import nucleus_types as N

    _hf_env(cfg)
    p = need(cfg, "nuclei_data", "out")
    n = cfg["nuclei"]
    folds = [list(f) for f in n["folds"] or []]
    if not folds:
        raise SystemExit("nuclei.folds を与える")
    data = torch.load(p["nuclei_data"], weights_only=False)
    _check_nuclei(data, folds, n.get("expect"))
    size = int(n["crop"])
    plan = N.train_plan(data, size, int(n["n_crops"]), int(n["n_pixels"]), int(n["seed"]))
    eplan = N.eval_plan(data, size)
    _log(f"学習用の切り出し {len(plan['image'])}，画素 {plan['label'].size}")
    device = torch.device(args.device)
    cs = _cs(cfg)
    for entry in _entries(cfg, args.model):
        enc_list = load_encoders([entry], device)
        for enc in enc_list:
            for tag in enc.tags:
                out = p["out"] / "nucleus_types" / tag.name
                if (out / "folds.csv").is_file() and not args.force:
                    _log(f"{out}: 済み")
                    continue
                t0 = time.time()
                ftrain = N.train_features(enc, tag, data, plan, device, size, int(cfg["batch"]))
                feval = N.eval_features(enc, tag, data, eplan, device, size, int(cfg["batch"]))
                t_feat = time.time() - t0
                _log(f"{tag.name}: 特徴 {tuple(ftrain.shape)}，{tuple(feval.shape)}（{t_feat:.0f} 秒）")
                enc.module.cpu()
                torch.cuda.empty_cache()
                r = N.run(data, plan, ftrain, feval, folds, device, cs, int(n["inner"]), int(n["seed"]),
                          int(cfg["probe"]["max_iter"]), log=_log)
                enc.module.to(device)
                out.mkdir(parents=True, exist_ok=True)
                r["folds"].to_csv(out / "folds.csv", index=False)
                r["nuclei"].to_csv(out / "nuclei.csv", index=False)
                r["inner"].to_csv(out / "inner.csv", index=False)
                conf = r["confusion"]
                frac = conf.div(conf.sum(1).replace(0, 1), axis=0)
                pd.concat({"count": conf, "fraction": frac}, axis=1).to_csv(out / "confusion.csv")
                summ = N.summarize_folds(r["folds"])
                meta = {"model": entry, "tag": tag.name, "commit": _code_commit(), "config_files": cfg.get("config_files"),
                        "C_grid": cs, "C": r["folds"].C.tolist(), "nuclei": {k: v for k, v in n.items() if k != "folds"},
                        "folds": folds, "probe": cfg["probe"], "n_train_crops": int(len(plan["image"])),
                        "feature_dim": int(ftrain.shape[1]), "seconds_features": round(t_feat, 1),
                        "seconds_total": round(time.time() - t0, 1), "summary": summ}
                (out / "config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str))
                _log(f"{tag.name}: Accuracy {summ['accuracy_mean']:.3f} ± {summ['accuracy_sd']:.3f}，"
                     f"Macro-F1 {summ['macro_f1_mean']:.3f} ± {summ['macro_f1_sd']:.3f}，"
                     f"Dice {summ['dice_mean_mean']:.3f} ± {summ['dice_mean_sd']:.3f}")
        del enc_list
        torch.cuda.empty_cache()
    return 0


def _write_results(path: Path, task: str, t: pd.DataFrame) -> None:
    """まとめの表を結果の形（``pathssl.eval.results``，mode full）でも書く．値の列（数）ごとに 1 行で，``<名前>_mean`` は値，
    ``<名前>_sd`` は補足，``lo``・``hi`` は区間（SegPath の dice_pooled）．"""
    from pathssl.eval.results import Result, write_results
    from pathssl.provenance import code_commit

    commit = code_commit()
    rows = []
    for r in t.to_dict("records"):
        sub = {k: r[k] for k in ("task",) if k in r}
        for k, v in r.items():
            if k in ("model", "task", "lo", "hi", "C") or k.endswith("_sd") or not isinstance(v, (int, float)):
                continue
            ci = (r.get("lo"), r.get("hi")) if k == "dice_pooled" else (None, None)
            extra = {**sub, **({"sd": r[k[:-5] + "_sd"]} if k.endswith("_mean") and k[:-5] + "_sd" in r else {})}
            rows.append(Result(model=str(r["model"]), checkpoint="", task=task, mode="full",
                               metric=k[:-5] if k.endswith("_mean") else k, value=v, ci_low=ci[0], ci_high=ci[1],
                               commit=commit, extra=extra))
    write_results(path, rows, append=False)


def cmd_nuclei_summary(args, cfg) -> int:
    p = need(cfg, "out")
    root = p["out"] / "nucleus_types"
    rows = []
    for d in sorted(root.iterdir()):
        if not (d / "config.json").is_file():
            continue
        meta = json.loads((d / "config.json").read_text())
        rows.append({"model": d.name, **meta["summary"]})
    if not rows:
        raise SystemExit(f"{root} に結果がない")
    t = pd.DataFrame(rows)
    t.to_csv(root / "summary.csv", index=False)
    _write_results(root / "results.jsonl", "nuclei_types", t)
    cols = ["model", "accuracy_mean", "accuracy_sd", "macro_f1_mean", "macro_f1_sd", "dice_mean_mean", "dice_mean_sd"]
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(t[cols].to_string(index=False))
    return 0


def cmd_nuclei_layers(args, cfg) -> int:
    from pathssl.bench.encoders import load_encoders
    from pathssl.patch.nucleus_head import extract_layers

    _hf_env(cfg)
    p = need(cfg, "nuclei_data", "nuclei_layers")
    data = torch.load(p["nuclei_data"], weights_only=False)
    device = torch.device(args.device)
    for entry in _entries(cfg, args.model):
        for enc in load_encoders([entry], device):
            for tag in enc.tags:
                out = p["nuclei_layers"] / tag.name
                if (out / "feats.npy").is_file() and not args.force:
                    _log(f"{out}: 済み")
                    continue
                extract_layers(enc, tag, data, out, device, int(cfg["nuclei"]["crop"]), args.batch, log=_log)
    return 0


def _head_name(args, cfg) -> str:
    return args.name or f"{args.model}-head-{cfg['nuclei_head']['mode']}"


def cmd_nuclei_head(args, cfg) -> int:
    from pathssl.patch import nucleus_head as H

    p = need(cfg, "nuclei_data", "nuclei_layers", "out")
    data = torch.load(p["nuclei_data"], weights_only=False)
    folds = [list(f) for f in cfg["nuclei"]["folds"]]
    _check_nuclei(data, folds, cfg["nuclei"].get("expect"))
    st = cfg["nuclei_head"]
    src = H.LayerTokens(p["nuclei_layers"] / args.model, st["mode"])
    device = torch.device(args.device)
    out = p["out"] / "nucleus_types" / _head_name(args, cfg) / "parts"
    for f in args.fold or range(1, len(folds) + 1):
        if (out / f"fold{f}" / "folds.csv").is_file() and not args.force:
            _log(f"{out / f'fold{f}'}: 済み")
            continue
        r = H.run(src, data, folds, device, st, int(cfg["nuclei"]["inner"]), int(st["seed"]), fold_ids=[f], log=_log)
        d = out / f"fold{f}"
        d.mkdir(parents=True, exist_ok=True)
        for k in ("folds", "nuclei", "curves"):
            r[k].to_csv(d / f"{k}.csv", index=False)
    return 0


def cmd_nuclei_head_merge(args, cfg) -> int:
    from pathssl.patch import nucleus_head as H

    p = need(cfg, "nuclei_data", "out")
    data = torch.load(p["nuclei_data"], weights_only=False)
    root = p["out"] / "nucleus_types" / _head_name(args, cfg)
    parts = sorted((root / "parts").glob("fold*"))
    r = {k: pd.concat([pd.read_csv(d / f"{k}.csv") for d in parts], ignore_index=True).sort_values("fold")
         for k in ("folds", "nuclei", "curves")}
    n_folds = len(cfg["nuclei"]["folds"])
    if len(r["folds"]) != n_folds:
        raise SystemExit(f"組が {len(r['folds'])} しかない（{n_folds} 組）")
    meta = {"model": args.model, "name": root.name, "commit": _code_commit(), "config_files": cfg.get("config_files"),
            "nuclei_head": cfg["nuclei_head"], "folds": cfg["nuclei"]["folds"], "epochs": r["folds"].epochs.tolist()}
    s = H.write(root, r, data["classes"], meta)
    _log(f"{root.name}: Accuracy {s['accuracy_mean']:.3f} ± {s['accuracy_sd']:.3f}（TTA {s['accuracy_tta_mean']:.3f} ± "
         f"{s['accuracy_tta_sd']:.3f}），Macro-F1 {s['macro_f1_mean']:.3f} ± {s['macro_f1_sd']:.3f}（TTA "
         f"{s['macro_f1_tta_mean']:.3f} ± {s['macro_f1_tta_sd']:.3f}）")
    return 0


def _tasks(cfg: dict, names: list[str] | None) -> list[str]:
    tasks = list(cfg["segpath"]["tasks"])
    if names:
        bad = set(names) - set(tasks)
        if bad:
            raise SystemExit(f"segpath.tasks にない: {sorted(bad)}")
        tasks = [t for t in tasks if t in names]
    return tasks


def cmd_segpath_cut(args, cfg) -> int:
    from pathssl.patch import segpath as S

    p = need(cfg, "segpath_zenodo", "segpath_tiles")
    sp = cfg["segpath"]
    for task in _tasks(cfg, args.task):
        out = p["segpath_tiles"] / task
        if (out / "index.csv").is_file() and not args.force:
            _log(f"{out}: 済み")
            continue
        archive = p["segpath_zenodo"] / f"{task}.tar.gz"
        if not (p["segpath_zenodo"] / f"{task}.tar.gz.md5ok").is_file():
            _log(f"{archive}: md5 をまだ確かめていない．飛ばす")
            continue
        antibody = task.split("_")[0]
        t0 = time.time()
        S.cut(archive, p["segpath_zenodo"] / f"{antibody}_fileinfo.csv", out, int(sp["n_train"]), int(sp["n_val"]),
              int(sp["seed"]), workers=int(args.workers or sp["workers"]), log=_log)
        _log(f"{task}: {time.time() - t0:.0f} 秒")
    return 0


def cmd_segpath(args, cfg) -> int:
    from pathssl.bench.encoders import load_encoders
    from pathssl.patch import segpath as S

    _hf_env(cfg)
    p = need(cfg, "segpath_tiles", "out")
    sp = cfg["segpath"]
    device = torch.device(args.device)
    cs = _cs(cfg)
    tasks = _tasks(cfg, args.task)
    for entry in _entries(cfg, args.model):
        for enc in load_encoders([entry], device):
            for tag in enc.tags:
                out = p["out"] / "segpath" / tag.name
                for task in tasks:
                    res = out / "tiles" / f"{task}.csv"
                    if res.is_file() and not args.force:
                        _log(f"{res}: 済み")
                        continue
                    root = p["segpath_tiles"] / task
                    if not (root / "index.csv").is_file():
                        _log(f"{root}: まだ切り分けていない．飛ばす")
                        continue
                    index = pd.read_csv(root / "index.csv")
                    t0 = time.time()
                    r = S.evaluate(enc, tag, root, index, device, cs, int(sp["n_pixels"]), int(sp["seed"]),
                                   int(cfg["batch"]), int(sp["workers"]), int(cfg["probe"]["max_iter"]), log=_log)
                    res.parent.mkdir(parents=True, exist_ok=True)
                    r["tiles"].to_csv(res, index=False)
                    v = S.task_values(r["tiles"])
                    meta = {"model": entry, "tag": tag.name, "task": task, "commit": _code_commit(),
                            "config_files": cfg.get("config_files"), "C": r["C"], "val_dice": r["val_dice"],
                            "n_train_tiles": r["n_train_tiles"], "n_val_tiles": r["n_val_tiles"],
                            "segpath": sp, "probe": cfg["probe"], "seconds": round(time.time() - t0, 1), **v}
                    (out / "tiles" / f"{task}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1,
                                                                           default=str))
                    _log(f"{tag.name} {task}: Dice（全画素）{v['dice_pooled']:.4f}，THUNDER 式 {v['dice_thunder']:.4f}，"
                         f"C {r['C']:g}（{time.time() - t0:.0f} 秒）")
        torch.cuda.empty_cache()
    return 0


def cmd_segpath_mini(args, cfg) -> int:
    from pathssl.patch import segpath as S

    p = need(cfg, "segpath_tiles")
    sp = cfg["segpath"]
    task = _tasks(cfg, [args.task])[0]
    root = p["segpath_tiles"] / task
    index = pd.read_csv(root / "index.csv")
    data = S.build_mini(root, index, task, args.n_train, args.n_val, args.n_test, int(sp["n_pixels"]), int(sp["seed"]),
                        workers=args.workers, log=_log)
    data["commit"] = _code_commit()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, out.with_suffix(".pt.part"))
    os.replace(out.with_suffix(".pt.part"), out)
    _log(f"{out}（{out.stat().st_size / 2**20:.0f} MiB）")
    return 0


def cmd_segpath_bound(args, cfg) -> int:
    from pathssl.patch import segpath as S

    p = need(cfg, "segpath_tiles", "out")
    sp = cfg["segpath"]
    device = torch.device(args.device)
    for n in sp["bound_grids"]:
        for task in _tasks(cfg, args.task):
            res = p["out"] / "segpath" / f"bound{n}" / "tiles" / f"{task}.csv"
            root = p["segpath_tiles"] / task
            if res.is_file() and not args.force or not (root / "index.csv").is_file():
                continue
            t = S.bound(root, pd.read_csv(root / "index.csv"), int(n), device, workers=int(sp["workers"]))
            res.parent.mkdir(parents=True, exist_ok=True)
            t.to_csv(res, index=False)
            v = S.task_values(t)
            (res.with_suffix(".json")).write_text(json.dumps({"task": task, "grid": n, **v}, indent=1))
            _log(f"上限の目安（{n}×{n}）{task}: Dice（全画素）{v['dice_pooled']:.4f}，THUNDER 式 {v['dice_thunder']:.4f}")
    return 0


def cmd_segpath_summary(args, cfg) -> int:
    from pathssl.patch import segpath as S

    p = need(cfg, "out")
    sp = cfg["segpath"]
    root = p["out"] / "segpath"
    tasks = list(sp["tasks"])
    n_boot, seed = int(sp["n_boot"]), int(sp["seed"])
    rows, boots = [], {}
    for d in sorted(x for x in root.iterdir() if (x / "tiles").is_dir()):
        model = d.name
        done = [t for t in tasks if (d / "tiles" / f"{t}.csv").is_file()]
        for ti, task in enumerate(done):
            t = pd.read_csv(d / "tiles" / f"{task}.csv")
            meta = json.loads((d / "tiles" / f"{task}.json").read_text())
            rows.append({"model": model, "task": task, **S.task_values(t), "C": meta.get("C")})
            boots[(model, task)] = S.boot_pooled(t, n_boot, seed * 1000 + tasks.index(task))
    if not rows:
        raise SystemExit(f"{root} に結果がない")
    tab = pd.DataFrame(rows)
    out = []
    for model, g in tab.groupby("model", sort=False):
        for r in g.itertuples():
            b = boots[(model, r.task)]
            out.append({**r._asdict(), "lo": float(np.quantile(b, 0.025)), "hi": float(np.quantile(b, 0.975))})
        if len(g) == len(tasks):
            b = np.mean([boots[(model, t)] for t in tasks], 0)
            out.append({"model": model, "task": "mean", "dice_pooled": float(g.dice_pooled.mean()),
                        "dice_thunder": float(g.dice_thunder.mean()), "dice_per_image_pos": float(g.dice_per_image_pos.mean()),
                        "lo": float(np.quantile(b, 0.025)), "hi": float(np.quantile(b, 0.975))})
    res = pd.DataFrame(out).drop(columns=["Index"], errors="ignore")
    res.to_csv(root / "tasks.csv", index=False)
    _write_results(root / "results.jsonl", "segpath", res)
    pairs = []
    for a, bm in sp.get("pairs") or []:
        for task in tasks + ["mean"]:
            if task == "mean":
                if not all((a, t) in boots and (bm, t) in boots for t in tasks):
                    continue
                da = np.mean([boots[(a, t)] for t in tasks], 0)
                db = np.mean([boots[(bm, t)] for t in tasks], 0)
                va = res[(res.model == a) & (res.task == "mean")].dice_pooled.iloc[0]
                vb = res[(res.model == bm) & (res.task == "mean")].dice_pooled.iloc[0]
            else:
                if (a, task) not in boots or (bm, task) not in boots:
                    continue
                da, db = boots[(a, task)], boots[(bm, task)]
                va = tab[(tab.model == a) & (tab.task == task)].dice_pooled.iloc[0]
                vb = tab[(tab.model == bm) & (tab.task == task)].dice_pooled.iloc[0]
            diff = da - db
            pairs.append({"a": a, "b": bm, "task": task, "diff": float(va - vb), "lo": float(np.quantile(diff, 0.025)),
                          "hi": float(np.quantile(diff, 0.975))})
    pd.DataFrame(pairs).to_csv(root / "bootstrap.csv", index=False)
    piv = res.pivot(index="task", columns="model", values="dice_pooled").reindex(tasks + ["mean"])
    with pd.option_context("display.width", 250, "display.precision", 3):
        print(piv.to_string())
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pathssl-patch", description="パッチトークンの評価")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, func, help_):
        q = sub.add_parser(name, help=help_)
        q.add_argument("--config", action="append", required=True, help="設定（configs/patch/base.yaml など）")
        q.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
        q.set_defaults(func=func)
        return q

    add("nuclei-prepare", cmd_nuclei_prepare, "細胞核の種類のデータをまとめる")
    q = add("nuclei", cmd_nuclei, "細胞核の種類の分類")
    q.add_argument("--model", action="append", help="models のこの名前だけ（既定はすべて）")
    q.add_argument("--force", action="store_true", help="済みのモデルも測り直す")
    q.add_argument("--device", default="cuda:0")
    add("nuclei-summary", cmd_nuclei_summary, "細胞核の種類の分類の表")
    q = add("nuclei-layers", cmd_nuclei_layers, "核ごとの切り出しの全ブロックの出力")
    q.add_argument("--model", action="append")
    q.add_argument("--batch", type=int, default=32)
    q.add_argument("--force", action="store_true")
    q.add_argument("--device", default="cuda:0")
    for name, func, help_ in (("nuclei-head", cmd_nuclei_head, "全ブロックの出力を読むヘッド"),
                              ("nuclei-head-merge", cmd_nuclei_head_merge, "ヘッドの組ごとの結果をまとめる")):
        q = add(name, func, help_)
        q.add_argument("--model", required=True, help="nuclei-layers のモデルの名前")
        q.add_argument("--name", help="結果の名前（既定 <モデル>-head-<mode>）")
        if name == "nuclei-head":
            q.add_argument("--fold", type=int, action="append", help="この組だけ（1 から）")
            q.add_argument("--force", action="store_true")
            q.add_argument("--device", default="cuda:0")
    q = add("segpath-cut", cmd_segpath_cut, "SegPath の切り分け")
    q.add_argument("--task", action="append")
    q.add_argument("--workers", type=int)
    q.add_argument("--force", action="store_true")
    q = add("segpath", cmd_segpath, "SegPath の評価")
    q.add_argument("--model", action="append")
    q.add_argument("--task", action="append")
    q.add_argument("--force", action="store_true")
    q.add_argument("--device", default="cuda:0")
    q = add("segpath-bound", cmd_segpath_bound, "SegPath の上限の目安")
    q.add_argument("--task", action="append")
    q.add_argument("--force", action="store_true")
    q.add_argument("--device", default="cuda:0")
    add("segpath-summary", cmd_segpath_summary, "SegPath の表と区間")
    q = add("segpath-mini", cmd_segpath_mini, "学習の中で回す SegPath の小さい組")
    q.add_argument("--task", required=True)
    q.add_argument("--out", required=True, help="出力（.pt）")
    q.add_argument("--n-train", type=int, required=True, help="学習用の元の画像の数（1 枚が 3×3 の入力）")
    q.add_argument("--n-val", type=int, required=True)
    q.add_argument("--n-test", type=int, required=True)
    q.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    files = [Path(f) for f in args.config]
    cfg = load_layered_config(files, base=files[0].with_name("base.yaml"), overrides=args.override)
    return int(args.func(args, cfg) or 0)


if __name__ == "__main__":
    sys.exit(main())
