"""隠し方の回帰の基準（``tests/golden/masks.json``）を作る．基準はコードを変えてから作り直さない．使い方: ``python -m tests.golden.generate_masks [--out ファイル]``．中身は ``tests/support/golden_masks.py``．
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tests.support import golden_masks as M


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=M.MASKS_FILE)
    args = ap.parse_args(argv)
    args.out.write_text(json.dumps(M.record(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
