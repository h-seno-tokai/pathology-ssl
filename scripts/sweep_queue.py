#!/usr/bin/env python
"""CAPI 型の探索（``configs/train/sweep/``）の学習を待ち行列で回す（1 本終わるたびに空いた枠へ次の 1 本を入れる）．

    python scripts/sweep_queue.py --queue <一覧> --slots 0:1,1:1 --workers 8 --runs <学習の出力の置き場> \
        --state <待ち行列の記録の置き場> [--code <リポジトリの木>] [--set log.offload=false ...] [--limit N] [--max-steps S]

- 一覧（``--queue``）: 1 行に 1 本の学習の名前（設定の ``name``．``configs/train/sweep/<小文字の名前>.yaml`` を読む）．
  ``#`` で始まる行と空の行は飛ばす．行を ``<名前> code=<木>`` と書くと，その学習だけその木の src と configs を使う．
- 枠: ``--slots`` の GPU:本数（例 0:3 は GPU 0 に 3 本）．各学習は CUDA_VISIBLE_DEVICES=<GPU>，--device cuda:0 で動かす．
- 学習: ``python -m pathssl.train run --config <code>/configs/train/base.yaml --config <code>/configs/train/sweep/<小文字の名前>.yaml
  --run-dir <runs>/<名前> --set data.workers=<workers> [--set ...]``．コードは ``--code``（既定はこの台本のあるリポジトリ）の
  src（PYTHONPATH）と configs を使う．学習の途中でコードが変わらないよう，固定した worktree や写しを渡すとよい．
  子は新しいセッション（start_new_session）で起動するので，待ち行列のプロセスが止まっても学習は続く．
- 再開: 出力に full_*.pt があれば ``--resume latest`` を付ける．
- 終わりの判定: 最後の teacher（ceil(total_samples / batch) × batch サンプル．``--set`` の optim.total_samples・optim.batch_size の
  上書きも見る）があり，終了の値が 0（引き継いだ学習や，待ち行列が止まっている間に終わった学習は終了の値が分からないので teacher だけで判定）．
- 失敗: それ以外の終わり方は ``--retry-wait`` 秒（既定 120）待ってから ``--resume latest`` で入れ直す．同じ full から進まずに
  ``--max-retries`` 回（既定 2）を超えて落ちたら failed に記録して飛ばす（full が進んでいたら回数を数え直す）．
- 入れる順: 最新の full のサンプル数が多い学習から先（同じなら待ち行列の順．入れ直しは先頭）．入れ直しの待ちの最中の学習が
  順で先に来るときは，その分の枠を空けておく（待ちの間に進みの少ない学習が枠を取らないように）．
- 学習を手で止める: ``<state>/stop/<名前>`` を置いてから，その学習を kill する（pid は pids/<名前>.pid）．
  止まった学習は stopped/<名前> に記録し，入れ直さない．入れ直すときは stop/<名前> と stopped/<名前> を消す．
- 待ち行列の記録（``--state``）: queue.log（起動・終了），logs/<名前>.log（学習の標準出力），pids/<名前>.pid（pid と枠），
  done/，failed/，stop/，stopped/，retries.json，status.json．待ち行列のプロセスを起動し直すと，生きている学習（pid の
  /proc/<pid>/cmdline に名前と pathssl.train がある）を枠に戻し，止まっている間に終わった学習（最後の teacher がある）は done にする．
- 待ち行列を止める: <state>/STOP を置くと新しい学習を入れない（走っている学習は終わるまで待つ）．
- ``--omp-threads N``: 各学習に OMP_NUM_THREADS=N を与える（1 枚の GPU に多くの学習を並べるとき，評価の CPU の計算の取り合いを減らす）．
- ``--limit N``: この起動で新しく入れる本数の上限（試し用．入れ直しは数えない）．``--max-steps S``: 各学習を S 回の更新で止める（試し用．
  終了の値 0 で止まったら done に「max-steps」と書く）．
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml


def log(state: Path, msg: str) -> None:
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    with open(state / "queue.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def parse_slots(spec: str) -> list[tuple[str, int]]:
    out = []
    for part in spec.split(","):
        gpu, _, n = part.partition(":")
        out += [(gpu, i) for i in range(int(n or 1))]
    return out


def final_samples(cfg_path: Path, sets: list[str]) -> int:
    """最後の teacher のサンプル数（設定のファイルの optim に，--set の optim.total_samples・optim.batch_size の上書きを重ねる）．"""
    o = dict(yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["optim"])
    for s in sets:
        key, _, v = s.partition("=")
        if key in ("optim.total_samples", "optim.batch_size"):
            o[key.split(".")[1]] = int(float(yaml.safe_load(v)))
    b = int(o["batch_size"])
    return math.ceil(int(o["total_samples"]) / b) * b


def finished(run_dir: Path, want: int) -> bool:
    return any(int(p.stem.split("_")[1]) >= want for p in (run_dir / "ckpt").glob("teacher_*.pt"))


def latest_full(run_dir: Path) -> int:
    return max((int(p.stem.split("_")[1]) for p in (run_dir / "ckpt").glob("full_*.pt")), default=-1)


def alive(pid: int, name: str) -> bool:
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
    except OSError:
        return False
    return name in cmd and "pathssl.train" in cmd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--slots", required=True)
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--retry-wait", type=float, default=120.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--poll", type=float, default=30.0)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--omp-threads", type=int, default=None)
    a = ap.parse_args()
    a.code = a.code.expanduser().resolve()

    state = a.state
    for d in ("logs", "pids", "done", "failed", "stop", "stopped"):
        (state / d).mkdir(parents=True, exist_ok=True)
    names, code_of = [], {}  # 行は「名前」か「名前 code=<木>」（木を書かなければ --code）
    for line in a.queue.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        extra = [p for p in parts[1:] if not p.startswith("code=")]
        if extra:
            raise SystemExit(f"一覧の行が読めない: {line!r}")
        names.append(parts[0])
        # 絶対の道にする（子は cwd=<木> で起動するので，相対の道だと --config と PYTHONPATH がずれる．~ も展開する）
        code_of[parts[0]] = next((Path(p[5:]).expanduser().resolve() for p in parts[1:] if p.startswith("code=")), a.code)
    cfgs = {n: code_of[n] / "configs/train/sweep" / f"{n.lower()}.yaml" for n in names}
    missing = [n for n, p in cfgs.items() if not p.is_file()]
    if missing:
        raise SystemExit(f"設定がない: {missing[:5]}")
    want = {n: final_samples(cfgs[n], a.set) for n in names}
    slots = parse_slots(a.slots)
    busy: dict[tuple[str, int], dict] = {}  # 枠 → {name, pid, popen}
    rpath = state / "retries.json"
    retries: dict[str, dict] = json.loads(rpath.read_text()) if rpath.is_file() else {}  # 名前 → {count, full, after}

    def mark_done(name: str, note: str = "") -> None:
        (state / "done" / name).write_text(f"{note}{time.strftime('%F %T')}")

    # 前の待ち行列のプロセスが起動した，生きている学習を枠に戻す．止まっている間に終わった学習は done にする
    for pf in (state / "pids").glob("*.pid"):
        d = json.loads(pf.read_text())
        name, pid, slot = d["name"], int(d["pid"]), (d["gpu"], int(d["idx"]))
        if alive(pid, name) and slot in slots and slot not in busy:
            busy[slot] = {"name": name, "pid": pid, "popen": None}
            log(state, f"引き継ぎ {name} pid {pid} GPU {slot[0]}#{slot[1]}")
        elif not alive(pid, name):
            pf.unlink()
    running = {b["name"] for b in busy.values()}
    for n in names:
        if n not in running and not (state / "done" / n).exists() and n in want and finished(a.runs / n, want[n]):
            mark_done(n, "起動し直したときに最後の teacher があった ")
            log(state, f"終了 {n}（待ち行列が止まっている間に終わった）")
    env = dict(os.environ, PYTHONPATH=str(a.code / "src"), PYTHONUNBUFFERED="1")
    if a.omp_threads:
        env["OMP_NUM_THREADS"] = str(a.omp_threads)
    started: set[str] = set()  # この起動で入れた学習（--limit は入れ直しを数えない）

    def pending() -> list[str]:
        """まだ入れる学習（走っていない，done・failed・stopped・stop でない．入れ直しの待ちの最中のものも含む）．"""
        running = {b["name"] for b in busy.values()}
        return [n for n in names
                if n not in running and not any((state / d / n).exists() for d in ("done", "failed", "stopped", "stop"))]

    def waiting(n: str, now: float) -> bool:
        return retries.get(n, {}).get("after", 0) > now

    def ordered(todo: list[str]) -> list[str]:
        """進んだ学習（最新の full のサンプル数が多いもの）から先に．同じ進みなら待ち行列の順（入れ直しは先頭）．"""
        prog = {n: latest_full(a.runs / n) for n in todo}
        return sorted(todo, key=lambda n: -prog[n])  # sorted は安定

    def launch(slot: tuple[str, int], name: str) -> None:
        run_dir = a.runs / name
        code = code_of[name]
        cmd = [a.python, "-u", "-m", "pathssl.train", "run", "--config", str(code / "configs/train/base.yaml"),
               "--config", str(cfgs[name]), "--run-dir", str(run_dir),
               "--device", "cuda:0", "--set", f"data.workers={a.workers}"]
        for s in a.set:
            cmd += ["--set", s]
        if list((run_dir / "ckpt").glob("full_*.pt")):
            cmd += ["--resume", "latest"]
        if a.max_steps:
            cmd += ["--max-steps", str(a.max_steps)]
        out = open(state / "logs" / f"{name}.log", "a", encoding="utf-8")
        out.write(f"\n# {time.strftime('%F %T')} GPU {slot[0]}: {' '.join(cmd)}\n")
        out.flush()
        p = subprocess.Popen(cmd, cwd=code, env={**env, "PYTHONPATH": str(code / "src"), "CUDA_VISIBLE_DEVICES": slot[0]}, stdout=out,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        busy[slot] = {"name": name, "pid": p.pid, "popen": p}
        (state / "pids" / f"{name}.pid").write_text(json.dumps({"name": name, "pid": p.pid, "gpu": slot[0], "idx": slot[1]}))
        log(state, f"起動 {name} pid {p.pid} GPU {slot[0]}#{slot[1]}" + (" 再開" if "--resume" in cmd else ""))

    def reap(slot: tuple[str, int]) -> None:
        b = busy[slot]
        name = b["name"]
        if b["popen"] is not None:
            code = b["popen"].poll()
            if code is None:
                return
        else:
            if alive(b["pid"], name):
                return
            code = None  # 引き継いだ学習は終了の値が分からない
        del busy[slot]
        (state / "pids" / f"{name}.pid").unlink(missing_ok=True)
        if finished(a.runs / name, want[name]) and code in (0, None):
            mark_done(name)
            log(state, f"終了 {name}")
        elif (state / "stop" / name).exists():
            (state / "stopped" / name).write_text(f"code {code} {time.strftime('%F %T')}")
            log(state, f"手で止めた {name}（終了の値 {code}．入れ直さない）")
        elif a.max_steps and code in (0, None):  # 引き継いだ試しは終了の値が分からないので，止まったら終わりとみる
            log(state, f"試しの終了 {name}（--max-steps {a.max_steps}）")
            mark_done(name, f"max-steps {a.max_steps} ")
        else:
            full = latest_full(a.runs / name)
            r = retries.get(name, {"count": 0, "full": None})
            r = {"count": 1 if r.get("full") != full else r["count"] + 1, "full": full}  # full が進んでいたら数え直す
            if r["count"] > a.max_retries:
                retries[name] = r
                (state / "failed" / name).write_text(f"code {code} full {full} {time.strftime('%F %T')}")
                log(state, f"失敗 {name}（終了の値 {code}，full {full} から進まずに {r['count']} 回．飛ばす）")
            else:
                r["after"] = time.time() + a.retry_wait
                retries[name] = r
                log(state, f"異常終了 {name}（終了の値 {code}，full {full} で {r['count']} 回目．{a.retry_wait:.0f} 秒後に入れ直す）")
                names.remove(name)
                names.insert(0, name)  # 待ちが過ぎたら次の空きで先に再開する
            rpath.write_text(json.dumps(retries))

    while True:
        for slot in list(busy):
            reap(slot)
        stop = (state / "STOP").exists()
        now = time.time()
        free = [s for s in slots if s not in busy]
        todo = ordered(pending()) if free and not stop else []
        if a.limit is not None:  # 上限に達したら，入れ直し（この起動で入れたもの）だけを入れる
            todo = [n for n in todo if n in started or len(started) < a.limit]
        for slot in free:
            if stop or not todo:
                break
            name = todo.pop(0)
            if waiting(name, now):
                # 入れ直しの待ちの学習が順で先なら，その枠を空けておく（待ちの間に進みの少ない学習が入らないように）
                continue
            launch(slot, name)
            started.add(name)
            if a.limit is not None and len(started) >= a.limit:
                todo = [n for n in todo if n in started]
        status = {"time": time.strftime("%F %T"), "running": {f"{g}#{i}": b["name"] for (g, i), b in sorted(busy.items())},
                  "pending": len(pending()), "done": len(list((state / "done").iterdir())),
                  "failed": sorted(p.name for p in (state / "failed").iterdir()),
                  "stopped": sorted(p.name for p in (state / "stopped").iterdir())}
        (state / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=1))
        rest = pending()
        if a.limit is not None:
            rest = [n for n in rest if n in started or len(started) < a.limit]
        if not busy and (stop or not rest):
            log(state, "待ち行列の終わり" + ("（STOP）" if stop and rest else "") +
                ("（--limit）" if a.limit is not None and pending() and not rest else ""))
            return 0
        time.sleep(a.poll)


if __name__ == "__main__":
    raise SystemExit(main())
