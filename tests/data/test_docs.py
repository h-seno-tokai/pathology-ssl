"""文書・設定の記述が，コードの値と食い違っていないことの確認．"""

import os
import re
import subprocess
import tomllib

import pytest
import yaml

from pathssl.data import __main__ as entry
from pathssl.data.core.config import DEFAULT_CONFIG, REPO_ROOT
from pathssl.data.reporting import publish
from pathssl.data.sources import idc

README = REPO_ROOT / "src" / "pathssl" / "data" / "README.md"
TOP_README = REPO_ROOT / "README.md"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "tests.yml"


def test_idc_version_is_the_package_version_everywhere_and_not_called_a_release():
    """``24.2.2`` は idc-index-data の版．IDC のデータのリリースは v24 なので，``IDC v24.2.2`` とは書かない．"""
    pin = re.search(r"idc-index-data==([\d.]+)", (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")).group(1)
    env = re.search(r"idc-index-data==([\d.]+)", (REPO_ROOT / "environments" / "environment.yml").read_text(encoding="utf-8")).group(1)
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))["idc"]["version"]
    assert idc.IDC_VERSION == pin == env == cfg
    readme = README.read_text(encoding="utf-8")
    assert f"idc-index-data {pin}" in readme
    assert f"v{pin}" not in readme and f"v{pin}" not in (idc.__doc__ or "")


def test_the_readme_gives_the_licences_and_dois_that_the_published_notice_gives():
    """公開先の NOTICE.md に書くライセンスと DOI は，README のデータ源の一覧にも書いてある（食い違わない）．"""
    readme = README.read_text(encoding="utf-8")
    for fact in ("CC BY 3.0", "CC BY-NC-SA 4.0", "doi:10.5281/zenodo.14041578", "doi:10.1038/s41467-024-54769-y", "Nature Communications 15, 10685 (2024)"):
        assert fact in readme and fact in publish.NOTICE_TEXT, fact


def test_the_readmes_run_only_subcommands_that_exist():
    """README の ``pathssl-data <サブコマンド>`` は実在するサブコマンドを指し，サブコマンドごとの例が詳細な README にある．"""
    named = {path: set(re.findall(r"pathssl-data (?!-)([a-z][a-z-]*)", path.read_text(encoding="utf-8"))) for path in (TOP_README, README)}
    assert named[TOP_README] <= set(entry.SUBCOMMANDS)
    assert named[README] == set(entry.SUBCOMMANDS)


def test_the_top_readme_gives_the_licences_of_the_code_and_of_the_masks():
    text = TOP_README.read_text(encoding="utf-8")
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["license"] == "MIT" and (REPO_ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")
    assert "MIT" in text
    assert "CC BY-NC-SA 4.0" in text and "CC BY-NC-SA 4.0" in publish.NOTICE_TEXT


def test_the_ci_workflow_runs_the_tests_with_the_supported_python_and_cpu_torch():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert set(workflow.get("on", workflow.get(True))) == {"push", "pull_request"}  # YAML 1.1 では ``on`` が True として読まれる
    steps = workflow["jobs"]["pytest"]["steps"]
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    setup = next(step for step in steps if step.get("uses", "").startswith("actions/setup-python@"))
    assert f">={setup['with']['python-version']}" == pyproject["project"]["requires-python"] and setup["with"]["cache"] == "pip"
    runs = [step["run"] for step in steps if "run" in step]
    torch = next(i for i, r in enumerate(runs) if "download.pytorch.org/whl/cpu" in r)
    package = next(i for i, r in enumerate(runs) if r.endswith('pip install -e ".[dev]"'))
    assert torch < package and runs[-1] == "python -m pytest -q"


def test_test_modules_share_code_only_through_the_support_package():
    """試験ファイルどうしは import しない．共有するものは ``tests/support/``（全体）か ``tests/data/support/`` に置く．"""
    pattern = re.compile(r"^\s*(?:from|import)\s+tests\.([\w.]+)", re.M)
    offenders = {}
    for path in (REPO_ROOT / "tests").rglob("*.py"):
        names = [n for n in pattern.findall(path.read_text(encoding="utf-8"))
                 if not n.startswith(("data.support", "support"))]
        if names:
            offenders[os.path.relpath(path, REPO_ROOT)] = names
    assert offenders == {}


def text_files():
    """git が追跡しているリポジトリの文書・コード・設定（git の作業ツリーの外では試験を飛ばす）．"""
    try:
        proc = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files", "-z"], capture_output=True)
    except FileNotFoundError:
        pytest.skip("git がない")
    if proc.returncode != 0:
        pytest.skip("git の作業ツリーの外（追跡しているファイルが分からない）")
    out = proc.stdout
    for name in out.decode("utf-8").split("\0"):
        path = os.path.join(REPO_ROOT, name)
        if name.endswith((".py", ".md", ".yaml", ".yml", ".toml")) and os.path.isfile(path):
            yield path


def test_text_files_use_one_punctuation_style():
    """句読点は「．」と「，」に揃える（READMEだけ「\u3002」「\u3001」が混ざっていた）．"""
    mixed = {}
    for path in text_files():
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        found = [c for c in ("\u3002", "\u3001") if c in text]
        if found:
            mixed[os.path.relpath(path, REPO_ROOT)] = [f"U+{ord(c):04X}" for c in found]
    assert mixed == {}
