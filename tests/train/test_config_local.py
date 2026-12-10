"""同じ場所の ``*.local.yaml`` を重ねる仕組みと，試験でそれを切る環境変数 ``PATHSSL_NO_LOCAL_CONFIG``．"""

from __future__ import annotations

import yaml

from pathssl.train.config import NO_LOCAL_ENV, load_train_config


def _write(path, data):
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def test_train_config_reads_local_unless_disabled(tmp_path, monkeypatch):
    _write(tmp_path / "base.yaml", {"version": 2, "name": None, "paths": {"runs": None}})
    _write(tmp_path / "base.local.yaml", {"paths": {"runs": "/somewhere"}})
    _write(tmp_path / "x.yaml", {"name": "X"})
    monkeypatch.delenv(NO_LOCAL_ENV, raising=False)
    cfg = load_train_config([tmp_path / "x.yaml"])
    assert cfg["paths"]["runs"] == "/somewhere" and cfg["name"] == "X"
    assert cfg["config_files"] == [str(tmp_path / "base.yaml"), str(tmp_path / "base.local.yaml"), str(tmp_path / "x.yaml")]
    monkeypatch.setenv(NO_LOCAL_ENV, "1")
    cfg = load_train_config([tmp_path / "x.yaml"])
    assert cfg["paths"]["runs"] is None and cfg["name"] == "X"
    assert cfg["config_files"] == [str(tmp_path / "base.yaml"), str(tmp_path / "x.yaml")]


def test_tests_run_without_local_config():
    import os

    assert os.environ.get(NO_LOCAL_ENV) == "1"
