import importlib
import logging
import os
import subprocess
import sys
import tomllib
import types
from pathlib import Path

import pytest

from pathssl.data import __main__ as entry
from pathssl.data.commands.common import COMMAND, MODULE_COMMAND, program_name
from pathssl.data.core.config import REPO_ROOT


def test_top_level_help(capsys):
    assert entry.main(["--help"]) == 0
    out = capsys.readouterr().out
    for name in ("manifest", "masks", "plan", "run", "gdc-download", "report", "publish"):
        assert name in out


def test_no_arguments_and_unknown_subcommand_return_2(capsys):
    assert entry.main([]) == 2
    assert entry.main(["bogus"]) == 2
    assert "不明なサブコマンド" in capsys.readouterr().err


def test_every_subcommand_module_has_the_interface():
    import argparse
    import importlib

    for name, (module_name, _) in entry.SUBCOMMANDS.items():
        module = importlib.import_module(module_name)
        parser = argparse.ArgumentParser()
        module.add_arguments(parser)
        assert callable(module.main), name
        assert any("--work-dir" in a.option_strings for a in parser._actions), name


def test_subcommand_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as e:
        entry.main(["manifest", "--help"])
    assert e.value.code == 0
    assert "--refresh-masks" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv0, expected",
    [
        ("/env/bin/pathssl-data", COMMAND),
        ("pathssl-data", COMMAND),
        ("/src/pathssl/data/__main__.py", MODULE_COMMAND),  # python -m pathssl.data
        ("/env/bin/pytest", MODULE_COMMAND),
        ("-c", MODULE_COMMAND),
        ("", MODULE_COMMAND),
    ],
)
def test_program_name_is_the_command_only_when_it_launched_us(monkeypatch, argv0, expected):
    monkeypatch.setattr(sys, "argv", [argv0, "plan"])
    assert program_name() == expected


def test_program_name_without_argv(monkeypatch):
    monkeypatch.setattr(sys, "argv", [])
    assert program_name() == MODULE_COMMAND


@pytest.mark.parametrize("argv0, prog", [("/env/bin/pathssl-data", "pathssl-data"), ("/src/pathssl/data/__main__.py", "python -m pathssl.data")])
def test_usage_is_written_with_the_launched_name(monkeypatch, capsys, argv0, prog):
    monkeypatch.setattr(sys, "argv", [argv0])
    assert entry.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"usage: {prog} <サブコマンド> [引数]\n")
    assert out.rstrip().endswith(f"各サブコマンドの引数は {prog} <サブコマンド> --help")
    for name in entry.SUBCOMMANDS:
        with pytest.raises(SystemExit) as e:
            entry.main([name, "--help"])
        assert e.value.code == 0
        assert capsys.readouterr().out.startswith(f"usage: {prog} {name} ")
    assert entry.main(["bogus"]) == 2
    assert f"usage: {prog} <サブコマンド> [引数]" in capsys.readouterr().err


def test_pyproject_registers_the_command_for_main():
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["scripts"][COMMAND] == "pathssl.data.__main__:main"
    module_name, function = pyproject["project"]["scripts"][COMMAND].split(":")
    assert getattr(importlib.import_module(module_name), function) is entry.main


def _run_help(cmd):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(cmd, capture_output=True, encoding="utf-8", env=env, timeout=120)


def test_python_dash_m_prints_the_usage_and_exits_zero():
    r = _run_help([sys.executable, "-m", "pathssl.data", "--help"])
    assert r.returncode == 0 and r.stdout.startswith("usage: python -m pathssl.data <サブコマンド> [引数]\n"), r.stderr


def test_the_installed_command_prints_the_usage_and_exits_zero():
    exe = Path(sys.executable).parent / COMMAND
    if not exe.exists():
        pytest.skip(f"{COMMAND} がない（pip install -e . で入れる）")
    r = _run_help([str(exe), "--help"])
    assert r.returncode == 0 and r.stdout.startswith("usage: pathssl-data <サブコマンド> [引数]\n"), r.stderr
    r = _run_help([str(exe)])  # 引数なしは使い方を出して 2
    assert r.returncode == 2 and r.stdout.startswith("usage: pathssl-data "), r.stderr


class _Records(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


def _fake_subcommand(monkeypatch, main):
    module = types.ModuleType("fake_subcommand")
    module.add_arguments = lambda parser: None
    module.main = main
    monkeypatch.setitem(sys.modules, "fake_subcommand", module)
    monkeypatch.setitem(entry.SUBCOMMANDS, "fake", ("fake_subcommand", "試験用"))
    logger = logging.getLogger("pathssl.data")
    handler = _Records()
    logger.addHandler(handler)
    return logger, handler


def test_an_unexpected_exception_in_any_subcommand_is_logged_and_returns_1(monkeypatch):
    def boom(args):
        raise OSError(28, "No space left on device")

    logger, handler = _fake_subcommand(monkeypatch, boom)
    try:
        assert entry.main(["fake"]) == 1
    finally:
        logger.removeHandler(handler)
    (rec,) = handler.records
    assert rec.levelno == logging.ERROR and "fake" in rec.getMessage() and rec.exc_info and "No space left" in str(rec.exc_info[1])


def test_a_message_exit_is_logged_and_returns_2_and_a_numeric_exit_is_passed_on(monkeypatch):
    def refuse(args):
        raise SystemExit("先に manifest を実行する")

    logger, handler = _fake_subcommand(monkeypatch, refuse)
    try:
        assert entry.main(["fake"]) == 2
        assert [r.getMessage() for r in handler.records] == ["先に manifest を実行する"]
        monkeypatch.setattr(sys.modules["fake_subcommand"], "main", lambda args: (_ for _ in ()).throw(SystemExit(7)))
        with pytest.raises(SystemExit) as e:
            entry.main(["fake"])
        assert e.value.code == 7
        monkeypatch.setattr(sys.modules["fake_subcommand"], "main", lambda args: None)
        assert entry.main(["fake"]) == 0
    finally:
        logger.removeHandler(handler)
