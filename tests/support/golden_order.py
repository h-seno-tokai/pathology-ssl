"""記録の順の回帰の基準（``tests/golden/record_order.json``）: 系統ごとに，3 回の更新で ``rec.add`` と ``rec.add_table`` を
呼んだ名前の列（``speed/`` を除く）．記録の表の列の順はこの順で決まる（分析の台本が読む）．"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch

from tests.support import golden as G

ORDER_FILE = G.GOLDEN_DIR / "record_order.json"


def record_orders(names=None) -> dict:
    names = list(names or G.FAMILIES)
    seen: dict[str, list] = {}
    current: list = []

    def capture(tr):
        step: dict = {"add": [], "table": []}
        current.append(step)

        def add(k, v):
            if not k.startswith("speed/"):
                step["add"].append(k)

        def add_table(k, v):
            step["table"].append(k)

        tr.rec.add = add
        tr.rec.add_table = add_table
        return {}, {}

    orig = G.capture_records
    G.capture_records = capture
    try:
        with tempfile.TemporaryDirectory() as tmp:
            deps: dict[str, Path] = {}
            for name in G.order(names):
                current.clear()
                _, ckpt = G.run_family(name, Path(tmp) / name, deps)
                deps[name] = ckpt
                if name in names:
                    seen[name] = [dict(s) for s in current]
    finally:
        G.capture_records = orig
    return seen


def write(path: Path = ORDER_FILE, names=None) -> None:
    path.write_text(json.dumps(record_orders(names), ensure_ascii=False, indent=0) + "\n", encoding="utf-8")


def read(path: Path = ORDER_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import os
    import sys

    os.environ["PATHSSL_NO_LOCAL_CONFIG"] = "1"
    torch.set_num_threads(1)
    write(Path(sys.argv[1]) if len(sys.argv) > 1 else ORDER_FILE)
