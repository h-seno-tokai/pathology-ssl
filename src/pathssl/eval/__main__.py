"""``pathssl-eval <サブコマンド>`` の入口（``python -m pathssl.eval`` でも同じ）．

- ``features``: 保存した teacher（学習していない backbone，または ``--encoder`` の外のモデル）で，スライドの集合の特徴と
  ルーティングを取り出す（外のモデルは特徴だけ）．
  集合は ``holdout``（ホールドアウト），``reserved``（予約した交差ブロック），``decomp``（組織バンクを除いた事前学習の，
  予約の後のスライド．寄与の分解に使う）．
- ``report``: 取り出した結果から，特徴の指標とルーティングの解析を計算して JSON と CSV に書く．
- ``scale-pairs``: ホールドアウトの，倍率の違う親と子と隣のタイルの組の特徴を取り出す（``pathssl.eval.pairs``）．
- ``light``: 学習中と同じ軽い評価（``pathssl.eval.callback``）を，保存した teacher か外のモデルで 1 回ずつ測る．
- ``scale``: 倍率による特徴の違いの 4 つの指標（``pathssl.eval.scale``）を計算して，評価のディレクトリごとに
  ``scale.json`` と ``scale.csv`` に書く（``--out`` を与えると，全部をまとめた表も書く）．

``--ckpt`` の backbone の構成は，``--override`` の ``model.`` の項目（例: ``model.readout=mean``）で上書きできる．
上書きしたときの既定の出力先は，評価のディレクトリの名前に上書きの値を付けたもの（例: ``teacher_025000192_readout-mean``）．
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from pathssl.eval.encoders import TIMM_KINDS  # noqa: E402
from pathssl.train.config import load_train_config, optional_path, require_paths  # noqa: E402

ORGAN_GROUPS = {"brain": ("GBM", "LGG"), "lung": ("LUAD", "LUSC"), "kidney": ("KICH", "KIRC", "KIRP")}


def _slide_sets(cfg: dict):
    from pathssl.train.data import load_slide_table, read_reserved

    paths = require_paths(cfg, "data_root")
    slides = load_slide_table(paths["data_root"])
    reserved = read_reserved(optional_path(cfg, "reserved"))  # null なら予約なし
    res = np.zeros(len(slides), dtype=bool)
    res[[slides.index[s] for s in reserved if s in slides.index]] = True
    sets = {
        "holdout": np.flatnonzero(slides.split == 1),
        "reserved": np.flatnonzero(res),
        "decomp": np.flatnonzero((slides.split == 0) & ~slides.bank & ~res),
    }
    return paths, slides, sets


def _model_overrides(items: list[str]) -> dict:
    """``--override`` のうち ``model.`` で始まるものを，backbone の構成の上書き（入れ子の辞書）にする．"""
    out: dict = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key.startswith("model."):
            continue
        node = out
        parts = key.split(".")[1:]
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return out


def _flat(d: dict, prefix: str = "") -> list[tuple[str, object]]:
    out = []
    for k, v in d.items():
        out += _flat(v, f"{prefix}{k}.") if isinstance(v, dict) else [(f"{prefix}{k}", v)]
    return out


def eval_dir(ckpt: Path, model: dict | None = None) -> Path:
    """``ckpt`` の評価の既定のディレクトリ（構成を上書きしたときは，その値を名前に付ける）．"""
    suffix = "".join(f"_{k}-{v}" for k, v in _flat(model or {}))
    return ckpt.parent.parent / "eval" / (ckpt.stem + suffix)


def _encoder(args, device: torch.device):
    """``--encoder``（外のモデル）のモジュール，種類，設定，出力のディレクトリ．"""
    from pathssl.eval.encoders import build_backbone

    if args.ckpt or args.untrained:
        raise SystemExit("--encoder は --ckpt・--untrained と一緒に与えない")
    if not args.config or not args.out_dir:
        raise SystemExit("--encoder では --config と --out-dir を与える")
    if args.weights and args.encoder != "kaiko_vits16":
        raise SystemExit("--weights は --encoder kaiko_vits16 だけ")
    module, kind = build_backbone({"name": args.encoder, "kind": args.encoder, "weights": args.weights}, device)
    return module, kind, load_train_config(args.config, overrides=args.override), Path(args.out_dir)


def _backbone(args, device: torch.device):
    """``--ckpt``（と構成の上書き）か ``--untrained`` の backbone，設定，出力のディレクトリ．"""
    from pathssl.eval.features import load_teacher
    from pathssl.backbone import build_vit, spec_from_dict

    if args.ckpt:
        model = _model_overrides(args.override)
        backbone, cfg = load_teacher(Path(args.ckpt), device, model=model)
        if args.config:
            cfg = {**cfg, "paths": load_train_config(args.config, overrides=args.override)["paths"]}
        out_dir = Path(args.out_dir) if args.out_dir else eval_dir(Path(args.ckpt), model)
    else:
        if not args.untrained or not args.config:
            raise SystemExit("--ckpt か，--untrained と --config を与える")
        cfg = load_train_config(args.config, overrides=args.override)
        torch.manual_seed(args.seed)
        model = cfg.get("model", {})
        backbone = build_vit(spec_from_dict({**model, "preset": args.untrained})).to(device).eval()
        if not args.out_dir:
            raise SystemExit("--untrained では --out-dir を与える")
        out_dir = Path(args.out_dir)
    return backbone, cfg, out_dir


def _write_table(rows: list[dict], stem: Path) -> None:
    """行を ``<stem>.json`` と ``<stem>.csv`` に書く．"""
    with open(stem.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1, default=str)
    keys = sorted({k for r in rows for k in r})
    with open(stem.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def cmd_features(args) -> int:
    from pathssl.eval.features import extract
    from pathssl.train.data import MAGCODES, build_shard_index

    device = torch.device(args.device)
    if args.encoder:
        backbone, kind, cfg, out_dir = _encoder(args, device)
    else:
        backbone, cfg, out_dir = _backbone(args, device)
        kind = "vit"
    paths, slides, sets = _slide_sets(cfg)
    split = "holdout" if args.set == "holdout" else "pretrain"
    idx = {m: build_shard_index(paths["data_root"], split, m, slides) for m in MAGCODES}
    chosen = sets[args.set][: args.limit] if args.limit else sets[args.set]
    iters: list = [None]
    if kind == "vit" and backbone.spec.recurrent is not None:
        iters = [2] if args.set == "decomp" else [2, 1, 3, 4, 5, 6]
    res = extract(backbone, idx, chosen, device, iters=iters, n_per=args.tiles, seed=args.seed, batch=args.batch,
                  workers=args.workers, kind=kind)
    res["set"] = args.set
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(res, out_dir / f"{args.set}.pt")
    print(f"{out_dir / (args.set + '.pt')}: {len(chosen):,} スライド", flush=True)
    return 0


def cmd_report(args) -> int:
    from pathssl.eval.metrics import effective_rank, knn_balanced_accuracy
    from pathssl.eval.routing import adjusted_within_r2, benjamini_hochberg, decompose, hellinger, permutation_test

    cfg = load_train_config(args.config)
    _, slides, _ = _slide_sets(cfg)
    d = Path(args.dir)
    rows: list[dict] = []

    def add(metric, value, **kw):
        rows.append({"metric": metric, "value": float(value), **kw})

    def labels(kind, s):
        return torch.from_numpy(getattr(slides, kind)[s])

    loaded = {k: torch.load(d / f"{k}.pt", weights_only=False) for k in ("holdout", "reserved", "decomp")
              if (d / f"{k}.pt").is_file()}
    # 特徴の指標
    if "holdout" in loaded:
        h = loaded["holdout"]
        for mag, t in h["tiles"].items():
            for r, f in t["feat"].items():
                add("effective_rank", effective_rank(f.float()), mag=mag, iters=r)
                mean, n = h["mean"][mag][r]
                ok = n > 0
                s = h["slides"][ok.numpy()]
                add("knn_project", knn_balanced_accuracy(mean[ok], labels("project", s), labels("patient", s)),
                    mag=mag, iters=r)
    if "reserved" in loaded:
        rv = loaded["reserved"]
        for mag in rv["mean"]:
            for r, (mean, n) in rv["mean"][mag].items():
                ok = n > 0
                s = rv["slides"][ok.numpy()]
                p, i, pt = labels("project", s), labels("institution", s), labels("patient", s)
                add("inst_given_project", knn_balanced_accuracy(mean[ok], i, pt, strata=p), mag=mag, iters=r)
                add("project_given_inst", knn_balanced_accuracy(mean[ok], p, pt, strata=i), mag=mag, iters=r)

    # ルーティングの解析
    tests: list[tuple[str, dict, float]] = []
    if "decomp" in loaded and loaded["decomp"]["routes"]:
        dc = loaded["decomp"]
        s_all = dc["slides"]
        for mag, routes in dc["routes"].items():
            for (block, it), c in routes.items():
                ok = c.sum(1) > 0
                s = s_all[ok]
                y = hellinger(c[ok])
                fac = {k: getattr(slides, k)[s] for k in ("project", "institution", "scanner", "year")}
                for k, v in decompose(y, fac).items():
                    add(f"decomp_{k}", v, mag=mag, block=block, iteration=it)
                for organ, projs in ORGAN_GROUPS.items():
                    names = slides.project_names
                    codes = [names.index(p) for p in projs if p in names]
                    sel = np.isin(slides.project[s], codes)
                    inst = slides.institution[s]
                    keep = np.zeros(len(s), dtype=bool)
                    for i in np.unique(inst[sel]):
                        have = set(slides.project[s][sel & (inst == i)].tolist())
                        if have >= set(codes):
                            keep |= sel & (inst == i)
                    if keep.sum() < 4:
                        continue
                    r2, p = permutation_test(y[keep], slides.project[s][keep], inst[keep], slides.patient[s][keep],
                                             n_perm=args.perm)
                    adj = adjusted_within_r2(r2, slides.project[s][keep], inst[keep])
                    tests.append(("organ_project_given_inst", {"mag": mag, "block": block, "iteration": it,
                                                               "organ": organ, "value": r2, "adj": adj}, p))
    if "reserved" in loaded and loaded["reserved"]["routes"]:
        rv = loaded["reserved"]
        for mag, routes in rv["routes"].items():
            for (block, it), c in routes.items():
                ok = c.sum(1) > 0
                s = rv["slides"][ok]
                y = hellinger(c[ok])
                p, i, pt = slides.project[s], slides.institution[s], slides.patient[s]
                r2, pv = permutation_test(y, p, i, pt, n_perm=args.perm)
                tests.append(("crossed_project_given_inst", {"mag": mag, "block": block, "iteration": it, "value": r2,
                                                             "adj": adjusted_within_r2(r2, p, i)}, pv))
                r2, pv = permutation_test(y, i, p, pt, n_perm=args.perm)
                tests.append(("crossed_inst_given_project", {"mag": mag, "block": block, "iteration": it, "value": r2,
                                                             "adj": adjusted_within_r2(r2, i, p)}, pv))
    if "holdout" in loaded and loaded["holdout"]["routes"]:
        h = loaded["holdout"]
        keys = set().union(*[set(v) for v in h["routes"].values()])
        for key in sorted(keys):
            ys, strata, mags = [], [], []
            for mi, (mag, routes) in enumerate(h["routes"].items()):
                if key not in routes:
                    continue
                c = routes[key]
                ok = c.sum(1) > 0
                ys.append(hellinger(c[ok]))
                strata.append(h["slides"][ok])
                mags.append(np.full(int(ok.sum()), mi))
            if len(ys) < 2:
                continue
            # スライドと倍率の組には使用頻度が 1 つしかないので，倍率の効果はスライドによらず共通とする
            mag_l, slide_l = np.concatenate(mags), np.concatenate(strata)
            r2, pv = permutation_test(np.concatenate(ys), mag_l, slide_l, n_perm=args.perm, common=True)
            tests.append(("mag_given_slide", {"block": key[0], "iteration": key[1], "value": r2,
                                              "adj": adjusted_within_r2(r2, mag_l, slide_l, common=True)}, pv))
    for name in sorted({t[0] for t in tests}):
        group = [t for t in tests if t[0] == name]
        q = benjamini_hochberg(np.array([t[2] for t in group]))
        for (_, kw, p), qq in zip(group, q):
            rows.append({"metric": name, **kw, "p": p, "q": float(qq)})

    _write_table(rows, d / "report")
    print(f"{d / 'report.csv'}: {len(rows)} 行", flush=True)
    return 0


def cmd_scale_pairs(args) -> int:
    from pathssl.eval.pairs import extract_pairs, make_pairs
    from pathssl.train.data import MAGCODES, build_shard_index

    device = torch.device(args.device)
    backbone, cfg, out_dir = _backbone(args, device)
    paths, slides, sets = _slide_sets(cfg)
    idx = {m: build_shard_index(paths["data_root"], "holdout", m, slides, coords=True) for m in MAGCODES}
    chosen = sets["holdout"][: args.limit] if args.limit else sets["holdout"]
    pairs = make_pairs(idx, chosen, n_per=args.pairs, seed=args.seed)
    n_slides = len(np.unique(pairs["slide"]))
    print(f"{len(pairs['child']):,} 組（{n_slides:,} スライド）", flush=True)
    iters = args.iters if args.iters is not None else (2 if backbone.spec.recurrent is not None else None)
    res = extract_pairs(backbone, idx, pairs, device, iters=iters, batch=args.batch, workers=args.workers)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(res, out_dir / "scale_pairs.pt")
    print(f"{out_dir / 'scale_pairs.pt'}: {len(pairs['child']):,} 組", flush=True)
    return 0


def cmd_scale(args) -> int:
    from pathssl.eval.scale import format_tables, scale_report

    cfg = load_train_config(args.config, overrides=args.override)
    _, slides, _ = _slide_sets(cfg)
    model = _model_overrides(args.override)
    dirs = [Path(d) for d in args.dir or []] + [eval_dir(Path(c), model) for c in args.ckpt or []]
    if not dirs:
        raise SystemExit("--dir か --ckpt を与える")
    everything: list[dict] = []
    for d in dirs:
        h = torch.load(d / "holdout.pt", weights_only=False) if (d / "holdout.pt").is_file() else None
        pr = torch.load(d / "scale_pairs.pt", weights_only=False) if (d / "scale_pairs.pt").is_file() else None
        if h is None and pr is None:
            print(f"{d}: holdout.pt も scale_pairs.pt もない", flush=True)
            continue
        rows = scale_report(h, pr, slides.project, slides.patient, kinds=args.kind, k=args.k, n_boot=args.boot,
                            seed=args.seed, log=lambda m: print(f"{d}: {m}", flush=True))
        _write_table(rows, d / "scale")
        print(f"{d / 'scale.csv'}: {len(rows)} 行\n{format_tables(rows)}", flush=True)
        everything += [{"model": d.parent.parent.name, "dir": str(d), **r} for r in rows]
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        _write_table(everything, out.with_suffix(""))
        print(f"{out.with_suffix('.csv')}: {len(everything)} 行", flush=True)
    return 0


def cmd_light(args) -> int:
    """学習中と同じ軽い評価（固定したタイルの k 近傍，症例のラベル，細胞核の種類，SegPath．パスと値は設定の paths と
    probe_extra）を，保存した teacher か外のモデルで 1 回ずつ測り，結果の形（mode light）で ``--out`` に足す．"""
    import time

    from pathssl.eval.callback import extra_probes, fixed_tile_probe, run_extra_probes
    from pathssl.eval.encoders import build_backbone
    from pathssl.eval.results import light_rows, write_results
    from pathssl.provenance import code_commit
    from pathssl.train.records import Recorder

    cfg = load_train_config(args.config, overrides=args.override)
    if args.no_knn:
        cfg["paths"]["probe"] = None
    dev = torch.device(args.device)
    entry = {"name": args.name}
    if args.kind:
        entry["kind"] = args.kind
    elif args.ckpt:
        entry["ckpt"] = args.ckpt
    else:
        raise SystemExit("--ckpt か --kind を与える")
    t0 = time.time()
    bb, _ = build_backbone(entry, dev)
    for p in bb.parameters():
        p.requires_grad_(False)
    out: dict[str, float] = {"load/seconds": time.time() - t0}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    probe = fixed_tile_probe(cfg, dev)
    if probe is not None:
        t0 = time.time()
        with torch.no_grad():
            out.update(probe.evaluate(bb, 0, Recorder(Path(args.out).parent, 1, 1, enabled=False)))
        out["probe/seconds"] = time.time() - t0
    out.update(run_extra_probes(extra_probes(cfg, dev), bb))
    samples = None
    if args.ckpt:
        samples = int(torch.load(args.ckpt, map_location="cpu", weights_only=False).get("samples") or 0) or None
    rows = light_rows(out, model=args.name, checkpoint=str(args.ckpt or args.kind), seed=None, commit=code_commit(),
                      samples=samples)
    write_results(Path(args.out), rows)
    keys = [k for k in out if k.endswith("knn_project/20x") or k.endswith("subtype3_case/r224")
            or k.endswith("macro_f1") or k.endswith("/dice") or k.endswith("seconds")]
    print(json.dumps({"model": args.name, **{k: round(float(out[k]), 4) for k in keys if k in out}}, ensure_ascii=False),
          flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pathssl-eval", description="学習した backbone の評価")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("features", help="特徴とルーティングを取り出す")
    p.add_argument("--ckpt", help="teacher_*.pt")
    p.add_argument("--untrained", help="学習していない backbone の構成（例: D12）．--config と --out-dir も与える")
    p.add_argument("--encoder", choices=TIMM_KINDS,
                   help="外のモデル（pathssl.eval.encoders の kind）．--config と --out-dir も与える")
    p.add_argument("--weights", help="--encoder kaiko_vits16 の重みのファイル（既定は torch.hub の置き場）")
    p.add_argument("--config", action="append", help="パスを与える設定（configs/train/base.yaml など）")
    p.add_argument("--set", required=True, choices=("holdout", "reserved", "decomp"))
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                   help="設定の上書き（例: model.layerscale=1.0．model. の項目は backbone の構成にも効く）")
    p.add_argument("--out-dir")
    p.add_argument("--tiles", type=int, default=64, help="スライドと倍率ごとのタイルの数")
    p.add_argument("--limit", type=int, help="先頭のこの数のスライドだけ（試し用）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    p.set_defaults(func=cmd_features)
    p = sub.add_parser("report", help="特徴の指標とルーティングの解析を計算する")
    p.add_argument("--dir", required=True, help="features の出力のディレクトリ")
    p.add_argument("--config", action="append", required=True, help="パスを与える設定")
    p.add_argument("--perm", type=int, default=1000, help="並べ替えの回数")
    p.set_defaults(func=cmd_report)
    p = sub.add_parser("scale-pairs", help="倍率の違う親と子と隣のタイルの組の特徴を取り出す")
    p.add_argument("--ckpt", help="teacher_*.pt")
    p.add_argument("--untrained", help="学習していない backbone の構成（例: D12）．--config と --out-dir も与える")
    p.add_argument("--config", action="append", help="パスを与える設定（configs/train/base.yaml など）")
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                   help="設定の上書き（例: model.readout=mean．--ckpt の backbone の構成にも効く）")
    p.add_argument("--out-dir", help="出力のディレクトリ（既定は ckpt の評価のディレクトリ）")
    p.add_argument("--pairs", type=int, default=64, help="スライドと倍率の組ごとの組の数の上限")
    p.add_argument("--iters", type=int, help="Recurrent Depth の反復回数（既定 2）")
    p.add_argument("--limit", type=int, help="先頭のこの数のスライドだけ（試し用）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=128, help="1 度に処理する組の数（画像はその 3 倍）")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    p.set_defaults(func=cmd_scale_pairs)
    p = sub.add_parser("scale", help="倍率による特徴の違いの指標を計算する")
    p.add_argument("--dir", action="append", help="評価のディレクトリ（holdout.pt と scale_pairs.pt の置き場）．複数可")
    p.add_argument("--ckpt", action="append", help="teacher_*.pt（その評価の既定のディレクトリを使う）．複数可")
    p.add_argument("--config", action="append", required=True, help="パスを与える設定")
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                   help="設定の上書き（model. の項目は --ckpt の評価のディレクトリの名前に効く）")
    p.add_argument("--kind", action="append", choices=("cls", "patch", "token"), help="特徴の種類（既定はあるものすべて）")
    p.add_argument("--k", type=int, default=20, help="k 近傍法の k")
    p.add_argument("--boot", type=int, default=1000, help="ブートストラップの回数")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="全部のディレクトリの行をまとめて書く先（.csv．同じ名前の .json も書く）")
    p.set_defaults(func=cmd_scale)
    p = sub.add_parser("light", help="学習中と同じ軽い評価を保存した teacher か外のモデルで測る")
    p.add_argument("--name", required=True, help="結果に書くモデルの名前")
    p.add_argument("--ckpt", help="teacher_*.pt（CAPI 型は predictor で束ねた表現）")
    p.add_argument("--kind", choices=TIMM_KINDS, help="外のモデル（pathssl.eval.encoders の kind）")
    p.add_argument("--config", action="append", required=True, help="パスと軽い評価の値を与える設定（configs/train/base.yaml など）")
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE", help="設定の上書き")
    p.add_argument("--no-knn", action="store_true", help="固定したタイルの k 近傍を測らない")
    p.add_argument("--out", required=True, help="結果を足す results.jsonl")
    p.add_argument("--device", default="cuda:0")
    p.set_defaults(func=cmd_light)
    args = ap.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
