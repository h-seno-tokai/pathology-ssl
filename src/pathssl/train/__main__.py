"""``pathssl-train <サブコマンド>`` の入口（``python -m pathssl.train`` でも同じ）．

- ``run``: 学習する（データ並列は ``torchrun --nproc_per_node=N -m pathssl.train run ...``）．
- ``probe-set``: 途中の評価に使う固定したタイルを選んで保存する．
- ``check``: 合成のデータで数ステップ回し，パラメータ数・速さ・メモリを表示する（データ並列は ``torchrun`` で同じように）．
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

# メモリの断片化を抑える（CUDA を初めて使う前に設定する）
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
import yaml  # noqa: E402

from pathssl.train.config import load_train_config, optional_path, require_paths  # noqa: E402


def _add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", action="append", required=True, help="設定のファイル（重ねて指定できる）")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="設定の上書き（例: optim.lr=1e-4）")


def _load(args) -> dict:
    return load_train_config(args.config, overrides=args.set)


def _dist() -> tuple[int, int, torch.device]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        # 途中の評価と重みの保存は rank 0 だけが行い，ほかの GPU は次の通信で待つので，待ちの上限を長くする
        torch.distributed.init_process_group("nccl", timeout=timedelta(minutes=60))
        rank = torch.distributed.get_rank()
        local = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local)
        return rank, world, torch.device("cuda", local)
    return 0, 1, None


def _trainer_class(cfg: dict):
    """学習のエンジン（手法は設定の ``ssl.method`` から ``pathssl.methods.registry`` が選ぶ）．"""
    from pathssl.methods.registry import METHODS, has_method, method_name

    if not has_method(cfg):
        raise SystemExit(f"ssl.method が不明: {method_name(cfg)!r}（{', '.join(sorted(METHODS))}）")
    from pathssl.train.engine import Engine

    return Engine


def cmd_run(args) -> int:
    rank, world, device = _dist()
    if args.resume and args.resume != "latest" and Path(args.resume).is_file():
        cfg = torch.load(args.resume, map_location="cpu", weights_only=False)["config"]
    else:
        cfg = _load(args)
    if device is None:
        device = torch.device(args.device)
        if device.type == "cuda":
            torch.cuda.set_device(device)
    run_dir = Path(args.run_dir) if args.run_dir else require_paths(cfg, "runs")["runs"] / cfg["name"]
    trainer = _trainer_class(cfg)(cfg, run_dir, device, rank, world)
    start = None
    if args.resume:
        ckpt = Path(args.resume) if args.resume != "latest" else max((run_dir / "ckpt").glob("full_*.pt"), default=None)
        if ckpt is None:
            raise SystemExit(f"再開するチェックポイントがない: {run_dir / 'ckpt'}")
        start = trainer.load(ckpt)
        print(f"再開: {ckpt}（ステップ {trainer.step}）", flush=True)
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        trainer.write_run_info(cfg)
        n = sum(p.numel() for p in trainer.student.backbone.parameters())
        print(f"{cfg['name']}: backbone {n:,} パラメータ，{trainer.sched.total:,} ステップ，出力 {run_dir}", flush=True)
        facts = trainer.algo.run_facts()
        if facts:
            print("手法の値: " + "，".join(f"{k} {v}" for k, v in facts.items()), flush=True)
    trainer.setup_data(start)
    trainer.run(args.max_steps)
    if world > 1:
        torch.distributed.destroy_process_group()
    return 0


def cmd_probe_set(args) -> int:
    import pandas as pd

    from pathssl.train.data import MAGCODES, build_shard_index, load_slide_table
    from pathssl.train.probe import build_probe_set

    cfg = _load(args)
    paths = require_paths(cfg, "data_root")
    out = Path(args.out) if args.out else require_paths(cfg, "probe")["probe"]
    slides = load_slide_table(paths["data_root"])
    hold = {m: build_shard_index(paths["data_root"], "holdout", m, slides) for m in MAGCODES}
    pre = {m: build_shard_index(paths["data_root"], "pretrain", m, slides) for m in MAGCODES}
    reserved = optional_path(cfg, "reserved")
    if reserved is None:  # 予約なし: 交差ブロックのタイルは選ばない
        cells = pd.DataFrame({"slide_id": [], "institution": [], "project": []})
    else:
        res = pd.read_csv(reserved)
        cells = res.assign(slide_id=res["slide_ids"].astype(str).str.split(";")).explode("slide_id")
        cells = cells[["slide_id", "institution", "project"]]
    d = build_probe_set(slides, hold, pre, cells, out, seed=args.seed)
    parts = d["part"]
    print(f"{out}: {len(parts):,} 枚（ホールドアウト {int((parts == 0).sum()):,}，交差ブロック {int((parts == 1).sum()):,}），"
          f"地図 {len(d['map_idx'])} 枚", flush=True)
    return 0


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _mem(fn, device: torch.device) -> float:
    """GPU のメモリの量（GiB．CPU では 0）．"""
    return fn(device) / 2 ** 30 if device.type == "cuda" else 0.0


def cmd_check(args) -> int:
    cfg = _load(args)
    rank, world, device = _dist()
    if device is None:
        device = torch.device(args.device)
        if device.type == "cuda":
            torch.cuda.set_device(device)
    with tempfile.TemporaryDirectory() as tmp:
        trainer = _trainer_class(cfg)(cfg, Path(tmp), device, rank, world)
        bb = trainer.student.backbone
        n_bb = sum(p.numel() for p in bb.parameters())
        n_all = sum(p.numel() for p in trainer.student.parameters())
        b = trainer.local_batch
        g = torch.Generator().manual_seed(0)
        import time

        import numpy as np

        rng = np.random.default_rng(rank)
        trainer._lookups = {k: torch.zeros(1, dtype=torch.long, device=device) for k in ("project", "organ", "institution")}
        trainer.n_groups = {"project": 1, "organ": 1, "institution": 1, "mag": 4}
        times = []
        for i in range(args.steps):
            batches = [trainer.synthetic_batch(b, g, rng) for _ in range(trainer.accum)]
            _sync(device)
            t0 = time.perf_counter()
            trainer.train_step(batches)
            _sync(device)
            times.append(time.perf_counter() - t0)
        dt = float(np.median(times[min(3, len(times) - 1):]))
        n_img = b * trainer.accum * world
        out = {"name": cfg.get("name"), "backbone_params": n_bb, "train_params": n_all, "batch": n_img,
               "accum_steps": trainer.accum, "gpus": world, "step_s": round(dt, 4), "img_per_s": round(n_img / dt, 1),
               "peak_gib": round(_mem(torch.cuda.max_memory_allocated, device), 2),  # rank 0 の GPU
               "reserved_gib": round(_mem(torch.cuda.max_memory_reserved, device), 2)}  # 確保した領域（nvidia-smi に近い）
        if rank == 0:
            print(json.dumps(out, ensure_ascii=False))
    if world > 1:
        torch.distributed.destroy_process_group()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pathssl-train", description="自己教師あり学習（DINO と iBOT，JEPA の系統）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="学習する")
    _add_config_args(p)
    p.add_argument("--run-dir", help="出力のディレクトリ（既定は paths.runs/<name>）")
    p.add_argument("--max-steps", type=int, help="このステップ数だけ進めて止める（試し用）")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--resume", nargs="?", const="latest", help="再開するチェックポイント（省略で最新の full_*.pt）")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("probe-set", help="途中の評価に使う固定したタイルを選んで保存する")
    _add_config_args(p)
    p.add_argument("--out", help="出力のファイル（既定は paths.probe）")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_probe_set)
    p = sub.add_parser("check", help="合成のデータで数ステップ回し，速さとメモリを表示する")
    _add_config_args(p)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--device", default="cuda:0")
    p.set_defaults(func=cmd_check)
    args = ap.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
