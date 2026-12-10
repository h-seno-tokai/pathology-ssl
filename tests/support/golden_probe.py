"""途中の評価（``pathssl.train.probe.Probe.features``）の MoE の振り分けの記録の回帰の基準（``tests/golden/probe_routes.json``）．

小さい MoE の ViT（MoE の層 2 つ）に 7 枚を 3 枚ずつ通し，特徴，パッチの平均，層・回・行ごとの topi と行の番号，
終わった後の MoE の層の記録の状態（``records`` と ``keep_topi``）を記録する．
基準はコードを変えてから作り直さない．使い方:
``python -m tests.support.golden_probe [ファイル]``．
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from tests.support import golden as G

PROBE_FILE = G.GOLDEN_DIR / "probe_routes.json"
SPEC = {"preset": "M12", "width": 64, "depth": 3, "heads": 2, "moe_blocks": [1, 2],
        "moe": {"expert_hidden": 32, "shared_hidden": 32}}
N_IMAGES, BATCH, SIZE = 7, 3, 64


def _sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:G.HASH_CHARS]


def record() -> dict:
    from pathssl.backbone import ViT, spec_from_dict
    from pathssl.train.probe import Probe

    torch.set_num_threads(G.THREADS)
    torch.manual_seed(0)
    vit = ViT(spec_from_dict(SPEC)).eval()
    p = Probe.__new__(Probe)  # 保存した評価の組を読まずに，画像だけを与える
    p.images = torch.randint(0, 256, (N_IMAGES, 3, SIZE, SIZE), dtype=torch.uint8)
    p.device, p.batch, p.n = torch.device("cpu"), BATCH, N_IMAGES
    feats, recs = p.features(vit)
    return {
        "features": _sha(feats),
        "means": _sha(p.last_means),
        "routes": [[block, [[r.iteration, _sha(r.topi), None if r.rows is None else r.rows.tolist()] for r in rs]]
                   for block, rs in recs],
        "after": [[i, m.records is None, bool(m.keep_topi)] for i, m in vit.moe_layers()],
    }


def write(path: Path = PROBE_FILE) -> None:
    path.write_text(json.dumps(record(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def read(path: Path = PROBE_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import sys

    write(Path(sys.argv[1]) if len(sys.argv) > 1 else PROBE_FILE)
