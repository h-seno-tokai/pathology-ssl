"""記録の順（``rec.add`` と ``rec.add_table`` の名前の列）が回帰の基準と同じ．手法の名前が系統の名前と
合う（ca，dino，ijepa）．"""

from __future__ import annotations

import pytest

from tests.support import golden as G
from tests.support import golden_order as O

# 系統の名前の頭 → 手法の名前（pathssl.methods.registry.method_name）
METHOD_OF_PREFIX = {"ca_": "ca", "di_": "dino", "ij_": "ijepa"}


def test_record_order_matches_golden():
    want = O.read()
    got = O.record_orders()
    assert set(got) == set(want)
    bad = [n for n in want if got[n] != want[n]]
    assert not bad, f"記録の順が違う系統: {bad}"


@pytest.mark.parametrize("name", list(G.FAMILIES))
def test_family_selects_its_method(name):
    from pathssl.methods.registry import method_name

    want = next(m for p, m in METHOD_OF_PREFIX.items() if name.startswith(p))
    cfg, _ = G.family_config(name)
    assert method_name(cfg) == want
