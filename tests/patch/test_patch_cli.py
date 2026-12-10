"""パッチトークンの評価のコマンド（``python -m pathssl.patch``）を合成のデータで通し，評価の回帰の基準と比べる:
nuclei-prepare（核の表・輪郭・画像から），nuclei（凍結した特徴の線形のヘッド），nuclei-summary，segpath-cut，segpath，
segpath-summary．モデルは重みが乱数の小さい ViT（preset と構成の上書き）．"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from tests.support import eval_golden as EG
from tests.support.eval_worlds import segpath_archive

REPO = Path(__file__).resolve().parents[2]
TINY = {"width": 64, "depth": 2, "heads": 2}


def _nuclei_world(root: Path) -> None:
    """画像 4 枚（300 × 300，症例 4）に核 6 個ずつ（種類 3）．核の表，輪郭の json，画像の tif を書く．"""
    from pathssl.patch.nucleus_types import fill_contour

    rng = np.random.default_rng(0)
    (root / "json").mkdir()
    (root / "images").mkdir()
    rows = []
    for i in range(4):
        img = rng.integers(0, 60, (300, 300, 3)).astype(np.uint8)
        nuc = {}
        for k in range(6):
            cy, cx = (int(v) for v in rng.integers(40, 260, 2))
            t = k % 3
            cont = [[cx - 5, cy - 4], [cx + 6, cy - 4], [cx + 6, cy + 7], [cx - 5, cy + 7]]
            rr, cc = fill_contour(cont, 300, 300)
            img[rr, cc, t] = 230
            nuc[str(k)] = {"contour": cont}
            rows.append({"case": f"c{i}", "image": f"im{i}", "nucleus": k, "type": ["a", "b", "c"][t],
                         "left": int(cc.min()), "right": int(cc.max()), "top": int(rr.min()), "bottom": int(rr.max())})
        Image.fromarray(img).save(root / "images" / f"im{i}.tif")
        (root / "json" / f"im{i}.json").write_text(json.dumps({"nuc": nuc}))
    pd.DataFrame(rows).to_csv(root / "nuclei.csv", index=False)


@pytest.mark.slow
@pytest.mark.eval_golden
def test_patch_commands(tmp_path):
    from pathssl.patch.__main__ import main

    _nuclei_world(tmp_path)
    zen = tmp_path / "zenodo"
    zen.mkdir()
    segpath_archive(zen)
    (zen / "ab_Type.tar.gz.md5ok").write_text("")
    shutil.copy(REPO / "configs" / "patch" / "base.yaml", tmp_path / "base.yaml")
    run = {"paths": {"nuclei_table": str(tmp_path / "nuclei.csv"), "nuclei_json": str(tmp_path / "json"),
                     "nuclei_images": str(tmp_path / "images"), "nuclei_data": str(tmp_path / "nuclei.pt"),
                     "out": str(tmp_path / "out"), "segpath_zenodo": str(zen), "segpath_tiles": str(tmp_path / "tiles")},
           "models": [{"name": "tiny", "preset": "D12", "model": TINY}],
           "batch": 8,
           "probe": {"c_min": 1.0e-2, "c_max": 1.0e+2, "n_c": 3, "max_iter": 50},
           "nuclei": {"classes": ["a", "b", "c"], "folds": [["c0"], ["c1"]], "n_crops": 4, "inner": 2},
           "segpath": {"tasks": ["ab_Type"], "n_train": 2, "n_val": 5, "workers": 2, "n_boot": 20}}
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(run))
    cfg = ["--config", str(tmp_path / "base.yaml"), "--config", str(tmp_path / "run.yaml")]
    for cmd in (["nuclei-prepare"], ["nuclei", "--device", "cpu"], ["nuclei-summary"], ["segpath-cut"],
                ["segpath", "--device", "cpu"], ["segpath-summary"]):
        assert main([cmd[0], *cfg, *cmd[1:]]) == 0, cmd
    out = tmp_path / "out"
    assert (out / "nucleus_types" / "tiny" / "folds.csv").is_file() and (out / "segpath" / "tasks.csv").is_file()
    root = str(tmp_path)
    EG.check("patch_commands", {"nuclei_data": EG.file_digest(tmp_path / "nuclei.pt", root),
                                "out": EG.tree_digest(out, root, skip=("results.jsonl",)),
                                "tiles": EG.tree_digest(tmp_path / "tiles", root)})
