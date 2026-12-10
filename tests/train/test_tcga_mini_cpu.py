"""小さな TCGA のデータ（``tests/fixtures/tcga_mini``）で，CAPI 型と DINO を CPU で数回更新し，チェックポイントを保存する．

``pathssl-train run --device cpu`` と同じ入口（``pathssl.train.__main__.main``）を呼ぶ．設定は ``configs/train`` の共通の値に
``tests/fixtures/smoke`` の小さな構成を重ねる．予約の一覧（``paths.reserved``）は与えない．
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "tests" / "fixtures" / "tcga_mini"
SMOKE = REPO / "tests" / "fixtures" / "smoke"
STEPS = 3
BATCH = 8


@pytest.mark.parametrize("base, smoke, method", [
    ("configs/train/base.yaml", "ca-smoke.yaml", "ca"),
    ("configs/train/dino/base.yaml", "dino-smoke.yaml", "dino"),
])
def test_cpu_training_saves_checkpoints(tmp_path, base, smoke, method):
    from pathssl.train.__main__ import main

    run = tmp_path / method
    samples = STEPS * BATCH
    rc = main(["run", "--config", str(REPO / base), "--config", str(SMOKE / smoke),
               "--set", f"paths.data_root={DATA}", "--set", f"optim.total_samples={samples}",
               "--set", f"log.ckpt_every={samples}", "--set", "log.teacher_every=null",
               "--run-dir", str(run), "--device", "cpu"])
    assert rc == 0
    teacher = run / "ckpt" / f"teacher_{samples:09d}.pt"
    full = run / "ckpt" / f"full_{samples:09d}.pt"
    assert teacher.is_file() and full.is_file()
    d = torch.load(full, map_location="cpu", weights_only=False)
    assert d["step"] == STEPS and d["config"]["ssl"]["method"] == method and "cuda_rng" not in d
    assert any(k.startswith("backbone.") for k in d["teacher"])
    # 評価の読み込みの道で読める
    from pathssl.eval.features import load_teacher

    vit, cfg = load_teacher(teacher, torch.device("cpu"))
    x = torch.randn(2, 3, vit.spec.img_size, vit.spec.img_size)
    with torch.no_grad():
        out = vit(x)
    assert out["cls"].shape[0] == 2 and torch.isfinite(out["cls"]).all()
    assert (run / "scalars.csv").is_file()


def test_cpu_training_resumes(tmp_path):
    """CPU で保存した full から再開できる（CUDA の乱数の状態を持たない）．"""
    from pathssl.train.__main__ import main

    run = tmp_path / "ca"
    args = ["run", "--config", str(REPO / "configs/train/base.yaml"), "--config", str(SMOKE / "ca-smoke.yaml"),
            "--set", f"paths.data_root={DATA}", "--set", f"optim.total_samples={4 * BATCH}",
            "--set", f"log.ckpt_every={2 * BATCH}", "--set", "log.teacher_every=null",
            "--run-dir", str(run), "--device", "cpu"]
    assert main([*args, "--max-steps", "2"]) == 0
    assert (run / "ckpt" / f"full_{2 * BATCH:09d}.pt").is_file()
    assert main([*args, "--resume", "latest"]) == 0
    assert (run / "ckpt" / f"teacher_{4 * BATCH:09d}.pt").is_file()
