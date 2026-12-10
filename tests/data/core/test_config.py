import argparse
from pathlib import Path

import pytest
import yaml

from pathssl.data.commands.common import add_common_arguments, make_workspace
from pathssl.data.core import config
from pathssl.data.tiles.align import AlignParams


def test_tracked_recipe_loads_and_validates():
    cfg = config.load_config([config.DEFAULT_CONFIG], auto_local=False)
    assert cfg.at("tiles.size") == 392 and cfg.at("tiles.jpeg_quality") == 90 and cfg.at("tiles.subsampling") == "4:2:0"
    assert [c for c, _ in cfg.targets] == ["m025", "m050", "m100", "m200"]
    assert cfg.at("allocation.totals") == {"m025": 5_000_000, "m050": 10_000_000, "m100": 5_000_000, "m200": None}
    assert cfg.at("holdout.salt") == "moevit-holdout-v1" and cfg.at("holdout.fraction") == 0.10 and cfg.at("holdout.min_patients") == 10
    assert cfg.at("tiles.min_tissue_frac") == 0.60 and cfg.at("tiles.upsample_tolerance") == 1.10
    assert cfg.at("batching.batch_bytes") == 400_000_000_000 and cfg.at("batching.min_free_bytes") == 300_000_000_000
    assert cfg.at("batching.max_raw_batches") == 2 and cfg.at("download.fstrim_cmd") == ""
    assert cfg.at("tiling.workers") == 24 and cfg.at("gdc.download.connections") == 64 and 8 <= cfg.at("idc.streams") <= 16
    assert cfg.at("shards.target_bytes") == 1_000_000_000 and cfg.at("masks.mpps") == [1.5, 1.0]
    # 位置合わせの救済の規則は，学習のデータを作ったときの値で入れる（キーがないときの既定は無効）
    assert cfg.at("tiling.mask_precision_min") == 0.85 and cfg.at("tiling.align.recall_min") == 0.95
    assert AlignParams.recall_min is None
    assert cfg.at("tiling.align.recall_precision_floor") == 0.03 and cfg.at("tiling.align.recall_max_mask_frac") == 0.80
    # 設定ファイルと，キーがないときの既定が同じ値
    assert (cfg.at("tiling.align.recall_precision_floor"), cfg.at("tiling.align.recall_max_mask_frac")) == (
        AlignParams.recall_precision_floor, AlignParams.recall_max_mask_frac)


def test_tracked_recipe_has_no_machine_paths():
    text = config.DEFAULT_CONFIG.read_text(encoding="utf-8")
    values = [v for v in _walk(yaml.safe_load(text)) if isinstance(v, str)]
    assert not [v for v in values if v.startswith("/") or v.startswith("~")]
    assert config.load_config([config.DEFAULT_CONFIG], auto_local=False).at("paths") == {}


def _walk(node):
    if isinstance(node, dict):
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)
    else:
        yield node


def test_magcode():
    assert [config.magcode(t) for t in (0.25, 0.5, 1.0, 2.0)] == ["m025", "m050", "m100", "m200"]


def test_deep_merge_overrides_nested_values_without_mutating():
    a = {"x": {"y": 1, "z": 2}, "k": [1]}
    b = {"x": {"y": 9}, "k": [2, 3], "n": None}
    assert config.deep_merge(a, b) == {"x": {"y": 9, "z": 2}, "k": [2, 3], "n": None}
    assert a == {"x": {"y": 1, "z": 2}, "k": [1]}


def write_cfg(tmp_path, name, extra=None):
    base = yaml.safe_load(config.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg = config.deep_merge(base, extra or {})
    path = tmp_path / name
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_local_overlay_is_merged_automatically(tmp_path):
    main = write_cfg(tmp_path, "tcga.yaml")
    (tmp_path / "tcga.local.yaml").write_text("paths:\n  work_dir: /somewhere\ndownload:\n  fstrim_cmd: 'echo trim'\n")
    cfg = config.load_config([main])
    assert cfg.at("paths.work_dir") == "/somewhere" and cfg.at("download.fstrim_cmd") == "echo trim"
    assert cfg.at("tiles.size") == 392
    assert config.load_config([main], auto_local=False).at("download.fstrim_cmd") == ""


def test_extra_config_wins_over_local(tmp_path):
    main = write_cfg(tmp_path, "tcga.yaml")
    (tmp_path / "tcga.local.yaml").write_text("tiling:\n  workers: 4\n")
    extra = tmp_path / "extra.yaml"
    extra.write_text("tiling:\n  workers: 7\n")
    assert config.load_config([main, extra]).at("tiling.workers") == 7


def test_missing_key_message():
    cfg = config.load_config([config.DEFAULT_CONFIG], auto_local=False)
    with pytest.raises(KeyError, match="tiles.nope"):
        cfg.at("tiles.nope")
    assert cfg.at("tiles.nope", 5) == 5


@pytest.mark.parametrize(
    "extra, match",
    [
        ({"tiles": {"size": 0}}, "tiles.size"),
        ({"tiles": {"min_tissue_frac": 1.5}}, "min_tissue_frac"),
        ({"holdout": {"fraction": 0}}, "holdout.fraction"),
        ({"tiles": {"targets": [0.25, 0.5, 1.0]}}, "allocation.totals"),
        ({"tiles": {"upsample_tolerance": 0.9}}, "upsample_tolerance"),
    ],
)
def test_validation_rejects(tmp_path, extra, match):
    path = write_cfg(tmp_path, "bad.yaml", extra)
    with pytest.raises(ValueError, match=match):
        config.load_config([path], auto_local=False)


def test_missing_config_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        config.load_config([tmp_path / "nope.yaml"])


def parse(argv):
    p = argparse.ArgumentParser()
    add_common_arguments(p, masks_dir=True, publish_dir=True)
    return p.parse_args(argv)


def test_workspace_precedence_cli_over_local_over_default(tmp_path):
    main = write_cfg(tmp_path, "tcga.yaml")
    (tmp_path / "tcga.local.yaml").write_text(f"paths:\n  work_dir: {tmp_path / 'from_local'}\n  masks_dir: {tmp_path / 'm_local'}\n")
    ws = make_workspace(parse(["--config", str(main)]))
    assert ws.root == (tmp_path / "from_local").resolve() and ws.masks_dir == (tmp_path / "m_local").resolve()
    ws = make_workspace(parse(["--config", str(main), "--work-dir", str(tmp_path / "w"), "--masks-dir", str(tmp_path / "m")]))
    assert ws.root == (tmp_path / "w").resolve() and ws.masks_dir == (tmp_path / "m").resolve()
    # マスクの置き場の既定は <work-dir>/grandqc_masks
    (tmp_path / "x").mkdir()
    other = write_cfg(tmp_path / "x", "tcga.yaml")
    ws = make_workspace(parse(["--config", str(other), "--work-dir", str(tmp_path / "w2")]))
    assert ws.masks_dir == (tmp_path / "w2" / "grandqc_masks").resolve() and ws.publish_dir is None


def test_workspace_requires_a_work_dir(tmp_path):
    main = write_cfg(tmp_path, "tcga.yaml")
    with pytest.raises(SystemExit):
        make_workspace(parse(["--config", str(main)]))


def test_workspace_layout(tmp_path):
    ws = config.Workspace(root=Path(tmp_path), cfg=config.load_config([config.DEFAULT_CONFIG], auto_local=False), masks_dir=Path(tmp_path) / "m")
    assert ws.slides_parquet == tmp_path / "meta" / "slides.parquet"
    assert ws.shards == tmp_path / "shards" and ws.tiles == tmp_path / "tiles" and ws.pilot == tmp_path / "pilot"
    assert ws.state == tmp_path / "state" and ws.logs == tmp_path / "logs" and ws.reports == tmp_path / "reports"
