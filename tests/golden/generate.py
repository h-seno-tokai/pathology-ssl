"""学習の系統ごとの回帰の基準（``tests/golden/<系統>.json``）を作る．

基準はコードを変えてから作り直さない（作り直すのは，挙動を変える修正を入れると決めたときだけ）．
使い方: ``python -m tests.golden.generate [系統 ...]``（省略ですべて）．系統の一覧と記録の中身は ``tests/support/golden.py``．
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

os.environ["PATHSSL_NO_LOCAL_CONFIG"] = "1"  # 試験と同じく，ローカルの設定を重ねない

from tests.support import golden as G  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*", help=f"系統（既定はすべて: {', '.join(G.FAMILIES)}）")
    ap.add_argument("--out", type=Path, default=G.GOLDEN_DIR)
    args = ap.parse_args(argv)
    names = args.names or list(G.FAMILIES)
    unknown = sorted(set(names) - set(G.FAMILIES))
    if unknown:
        raise SystemExit(f"知らない系統: {unknown}")
    args.out.mkdir(parents=True, exist_ok=True)
    deps: dict[str, Path] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in G.order(names):
            rec, ckpt = G.run_family(name, Path(tmp) / name, deps)
            deps[name] = ckpt
            if name in names:
                G.write(rec, args.out / f"{name}.json")
                print(f"{name}: {args.out / f'{name}.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
