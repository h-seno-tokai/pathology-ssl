"""学習の系統ごとの回帰の基準（``tests/golden/<系統>.json``）と，今のコードの挙動を比べる．

基準を作ったときと同じ環境（torch の版，CPU の命令セット，machine）ではビット単位の一致を求める．環境が違えば既定で
失敗にする．``PATHSSL_GOLDEN_TOLERANT=1`` を与えたときだけ近さで比べる（``sched/`` の記録と群の lr・weight decay は
ビット単位，3 回の後の重みは更新の差で比べる．近いが違う所は警告に出す）．``PATHSSL_GOLDEN_STRICT=1`` は近さの指定より強い．
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import pytest

from tests.support import golden as G

_CACHE: dict[str, tuple[dict, Path]] = {}


@pytest.fixture(scope="module")
def workdir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("golden")


def _run(name: str, work: Path) -> dict:
    """系統を回す（依存する系統を先に回し，結果はこの試験の間だけ覚えておく）．"""
    for n in G.order([name]):
        if n not in _CACHE:
            deps = {k: v[1] for k, v in _CACHE.items()}
            _CACHE[n] = G.run_family(n, work / n, deps)
    return _CACHE[name][0]


def _mode(platform: dict) -> bool:
    """近さで比べるか（真）．環境が違い，近さの指定がなければ失敗にする．"""
    here = G.platform_info()
    same = all(platform.get(k) == v for k, v in here.items())
    if same or os.environ.get("PATHSSL_GOLDEN_STRICT") == "1":
        return False
    if os.environ.get("PATHSSL_GOLDEN_TOLERANT") == "1":
        return True
    pytest.fail(f"基準と環境が違う（基準 {platform}，今 {here}）．ビット単位では比べられない．"
                "近さで比べるなら PATHSSL_GOLDEN_TOLERANT=1 を与える")


def test_every_family_has_a_golden_file_and_back():
    files = {p.stem for p in G.GOLDEN_DIR.glob("*.json")} - {"presets", "masks", "record_order", "probe_routes"}
    assert files == set(G.FAMILIES)


@pytest.mark.parametrize("name", list(G.FAMILIES))
def test_family_matches_golden(name, workdir):
    want = G.read(G.golden_path(name))
    tolerant = _mode(want["platform"])
    got = _run(name, workdir)
    diff, near = G.compare(want, got, tolerant=tolerant)
    assert not diff, f"{name}: 基準と違う所 {len(diff)} 件（近いが違う所 {len(near)} 件を含む）\n" + "\n".join(diff[:40])
    if near:
        warnings.warn(f"{name}: 基準と環境が違い，近いが違う所が {len(near)} 件: {near[:5]}", stacklevel=1)
