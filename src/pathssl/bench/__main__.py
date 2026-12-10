"""``pathssl-bench <サブコマンド>`` の入口（``python -m pathssl.bench`` でも同じ）．

- ``prepare``: 症例の表，タイルの選択，2 つの課題の分割（手順 1）．
- ``extract``: スライドを写しながら，タイルの特徴の取り出しと領域の切り出し（手順 2）．
- ``tokens``: 領域のパッチトークンと，MoE のエキスパートの選び方の記録の取り出し．
- ``cls``: 症例の分類（ABMIL）の学習．
- ``count``: 領域ごとの数の回帰のヘッドの学習．
- ``routing``: ルーティングの解析．
- ``summary``: 結果のまとめ（値と区間）．
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pathssl.bench.config import load_bench_config, need


def _log(msg: str) -> None:
    print(msg, flush=True)


def _hf_env(cfg: dict) -> None:
    cache = (cfg.get("paths") or {}).get("hf_cache")
    if cache:
        os.environ["HF_HUB_CACHE"] = str(Path(cache).expanduser())
        os.environ["HF_HUB_OFFLINE"] = "1"


def _model_entries(cfg: dict, names: list[str] | None) -> list[dict]:
    entries = cfg.get("models") or []
    if names:
        entries = [e for e in entries if e["name"] in names]
        missing = set(names) - {e["name"] for e in entries}
        if missing:
            raise SystemExit(f"models にない: {sorted(missing)}")
    if not entries:
        raise SystemExit("評価するモデルがない（設定の models）")
    return entries


def cmd_prepare(args, cfg) -> int:
    from pathssl.bench.cases import read_ids, read_labels
    from pathssl.bench.prepare import build_cases

    p = need(cfg, "labels", "records", "work")
    sub = None
    if (cfg["paths"] or {}).get("subgroups"):
        t = pd.read_csv(need(cfg, "subgroups")["subgroups"], dtype=str)
        sub = t.set_index(t.columns[0])[t.columns[1]]
    exclude = read_ids(need(cfg, "exclude")["exclude"]) if cfg["paths"].get("exclude") else set()
    labels = read_labels(p["labels"])
    cases, tiles = build_cases(labels, p["records"], cfg["extract"]["tiles"], sub, exclude, workers=args.workers)
    p["work"].mkdir(parents=True, exist_ok=True)
    cases.to_parquet(p["work"] / "cases.parquet")
    tiles.to_parquet(p["work"] / "tiles20.parquet")
    n_cls, n_cnt = int(cases.cls_selected.sum()), int((cases.cnt_fold > 0).sum())
    _log(f"{len(cases)} 症例（除いた {int((cases.excluded != '').sum())}），分類 {n_cls}，数 {n_cnt}，タイル {len(tiles)}")
    return 0


def cmd_extract(args, cfg) -> int:
    from pathssl.bench.encoders import load_encoders
    from pathssl.bench.extract import run_extract

    _hf_env(cfg)
    p = need(cfg, "slides", "records", "work", "stage")
    allowed = need(cfg, "allowed")["allowed"] if cfg["paths"].get("allowed") else None
    device = torch.device(args.device)
    encoders = load_encoders(_model_entries(cfg, args.model), device)
    cases = pd.read_parquet(p["work"] / "cases.parquet")
    tiles = pd.read_parquet(p["work"] / "tiles20.parquet")
    if args.limit:
        keep = sorted(cases.case_id[cases.cls_selected | (cases.cnt_fold > 0)])[: args.limit]
        cases = cases[cases.case_id.isin(keep)]
    e = cfg["extract"]
    run_extract(cases, tiles, encoders, slides_dir=p["slides"], records_dir=p["records"], work=p["work"],
                stage_dir=p["stage"], allowed_dir=allowed, device=device, n_regions=e["regions"], batch=e["batch"],
                save_every=e["save_every"], ahead=e["ahead"], workers=e["workers"], log=_log)
    return 0


def cmd_tokens(args, cfg) -> int:
    from pathssl.bench.encoders import load_encoders
    from pathssl.bench.tokens import extract_tokens

    _hf_env(cfg)
    p = need(cfg, "work", "local")
    device = torch.device(args.device)
    regions = pd.read_parquet(p["local"] / "regions40.parquet")
    for enc in load_encoders(_model_entries(cfg, args.model), device):
        for tag in enc.tags:
            out = p["local"] / "tokens" / f"{tag.name}.pt"
            if out.is_file():
                _log(f"{out}: 済み")
                continue
            r = extract_tokens(enc, tag, regions, p["local"] / "regions40", device, batch=cfg["extract"]["batch"])
            routes = r.pop("routes")
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(r, out)
            if routes:
                rp = p["work"] / "routes" / f"{tag.name}.pt"
                rp.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"case_id": r["case_id"], "index": r["index"], "routes": routes,
                            "n_experts": enc.module.spec.moe.n_experts}, rp)
            _log(f"{out}: {len(r['case_id'])} 領域")
    return 0


def cmd_cls(args, cfg) -> int:
    from pathssl.bench.abmil import AbmilSettings
    from pathssl.bench.extract import load_features
    from pathssl.bench.tasks import run_cls

    p = need(cfg, "work", "local")
    cases = pd.read_parquet(p["work"] / "cases.parquet")
    st = AbmilSettings(**{**cfg["cls"]["settings"], **({"lr": args.lr} if args.lr else {})})
    for tag in args.tag:
        src = p["local"] / "features" / tag / "tiles20.pt"
        ids, feat, _ = load_features(src if src.is_file() else p["work"] / "features" / tag / "tiles20.pt")
        name = tag + (f"_lr{args.lr:g}" if args.lr else "")
        run_cls(cases, ids, feat, p["work"] / "results" / "cls" / name, cfg.get("classes"), seeds=range(cfg["cls"]["seeds"]),
                settings=st, device=args.device, log=_log)
    return 0


def cmd_count(args, cfg) -> int:
    from pathssl.bench.counting import CountSettings
    from pathssl.bench.tasks import run_count

    p = need(cfg, "work", "local")
    targets = cfg.get("count_targets")
    if not targets:
        raise SystemExit("count_targets（数える種類の列の名前）を設定で与える")
    cases = pd.read_parquet(p["work"] / "cases.parquet")
    regions = pd.read_parquet(p["work"] / "regions40.parquet")
    st = CountSettings(**cfg["count"]["settings"])
    for tag in args.tag:
        tokens = torch.load(p["local"] / "tokens" / f"{tag}.pt", weights_only=False)
        run_count(cases, regions, tokens, list(targets), p["work"] / "results" / "count" / tag,
                  seeds=range(cfg["count"]["seeds"]), settings=st, device=args.device, log=_log)
        if args.delete_tokens:
            (p["local"] / "tokens" / f"{tag}.pt").unlink()
    return 0


def cmd_routing(args, cfg) -> int:
    from pathssl.bench import images as I
    from pathssl.bench import routing as R
    from pathssl.bench.tasks import class_index

    p = need(cfg, "work", "local", "objects")
    n_types = int(cfg["routing"]["object_types"])
    regions = pd.read_parquet(p["work"] / "regions40.parquet").set_index(["case_id", "index"])
    objects = pd.read_parquet(p["objects"])
    cases = pd.read_parquet(p["work"] / "cases.parquet").set_index("case_id")
    rows, tests = [], []
    for tag in args.tag:
        d = torch.load(p["work"] / "routes" / f"{tag}.pt", weights_only=False)
        ids, idxs = list(d["case_id"]), np.asarray(d["index"])
        n_tok = R.GRID * R.GRID
        labels = np.empty(len(ids) * n_tok, dtype=np.int64)
        bright = np.empty(len(ids) * n_tok)
        obj = {k: g for k, g in objects.groupby(["case_id", "index"])}
        cur_case, imgs = None, None
        for i, (cid, ix) in enumerate(zip(ids, idxs)):
            x, y = regions.loc[(cid, int(ix)), ["x", "y"]]
            g = obj.get((cid, int(ix)))
            conts = [] if g is None else list(g["contour"])
            types = [] if g is None else list(g["type"])
            labels[i * n_tok:(i + 1) * n_tok] = R.token_labels(conts, types, int(x), int(y), n_types)
            if cid != cur_case:
                imgs, cur_case = I.read_region_tar(p["local"] / "regions40" / f"{cid}.tar"), cid
            a = np.asarray(I.center(imgs[I.region_name(cid, int(ix))]).convert("L"), dtype=np.float64)
            bright[i * n_tok:(i + 1) * n_tok] = a.reshape(R.GRID, R.TOKEN, R.GRID, R.TOKEN).mean(axis=(1, 3)).reshape(-1)
        strata = R.brightness_strata(bright)
        region = np.repeat(np.arange(len(ids)), n_tok)
        case_codes, case_names = pd.factorize(pd.Series(ids))
        case_tok = np.repeat(case_codes, n_tok)
        y_cls, _ = class_index(cases.loc[case_names, "label"], cfg.get("classes"))
        grp = pd.factorize(cases.loc[case_names, "scan_group"])[0]
        e = int(d["n_experts"])
        for (block, it), topi in sorted(d["routes"].items()):
            t = topi.reshape(-1, topi.shape[-1])
            st = R.token_type_stats(t, labels, region, strata, n_types, e, n_perm=args.perm)
            rows.append({"tag": tag, "block": block, "iteration": it, **st})
            usage = R.case_usage(t, case_tok, len(case_names), e)
            for name, (r2, pv) in R.case_label_tests(usage, y_cls, grp, n_perm=args.perm).items():
                tests.append({"tag": tag, "block": block, "iteration": it, "test": name, "r2": r2, "p": pv})
            _log(f"{tag} ブロック {block} 反復 {it}: nmi(物体) {st['nmi_objects']:.4f}（偶然 {st['nmi_objects_chance']:.4f}）")
    out = p["work"] / "results" / "routing"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "token_types.csv", index=False)
    t = pd.DataFrame(tests)
    if len(t):
        t["q"] = np.nan
        for _, g in t.groupby(["tag", "test"]):
            t.loc[g.index, "q"] = R.benjamini_hochberg(g.p.to_numpy())
    t.to_csv(out / "case_tests.csv", index=False)
    return 0


def cmd_summary(args, cfg) -> int:
    from pathssl.bench.tasks import summarize

    p = need(cfg, "work")
    pairs = [tuple(x) for x in (cfg.get("summary") or {}).get("pairs") or []]
    out = summarize(p["work"], pairs)
    _log(f"{p['work'] / 'results' / 'summary.csv'}: {len(out)} 行")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pathssl-bench", description="下流タスクによる評価")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, func, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--config", action="append", required=True, help="設定（configs/bench/base.yaml など）")
        p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE", help="設定の上書き")
        p.set_defaults(func=func)
        return p

    p = add("prepare", cmd_prepare, "症例の表，タイルの選択，分割")
    p.add_argument("--workers", type=int, default=8)
    p = add("extract", cmd_extract, "タイルの特徴の取り出しと領域の切り出し")
    p.add_argument("--model", action="append", help="models のこの名前だけ（既定はすべて）")
    p.add_argument("--limit", type=int, help="先頭のこの数の症例だけ（試し用）")
    p.add_argument("--device", default="cuda:0")
    p = add("tokens", cmd_tokens, "領域のパッチトークンとルーティングの記録")
    p.add_argument("--model", action="append")
    p.add_argument("--device", default="cuda:0")
    p = add("cls", cmd_cls, "症例の分類（ABMIL）")
    p.add_argument("--tag", action="append", required=True)
    p.add_argument("--lr", type=float, help="学習率を変える（結果のタグに _lr<値> を付ける）")
    p.add_argument("--device", default="cuda:0")
    p = add("count", cmd_count, "領域ごとの数の回帰")
    p.add_argument("--tag", action="append", required=True)
    p.add_argument("--delete-tokens", action="store_true", help="学習の後にパッチトークンを消す")
    p.add_argument("--device", default="cuda:0")
    p = add("routing", cmd_routing, "ルーティングの解析")
    p.add_argument("--tag", action="append", required=True)
    p.add_argument("--perm", type=int, default=1000)
    add("summary", cmd_summary, "結果のまとめ")
    args = ap.parse_args(argv)
    cfg = load_bench_config(args.config, args.override)
    return int(args.func(args, cfg) or 0)


if __name__ == "__main__":
    sys.exit(main())
