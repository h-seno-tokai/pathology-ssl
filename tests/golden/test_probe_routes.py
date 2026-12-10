"""途中の評価の MoE の振り分けの記録が回帰の基準と同じで，評価の後に記録が止まる．"""

from __future__ import annotations

from tests.support import golden_probe as P


def test_probe_routes_match_golden():
    want = P.read()
    got = P.record()
    assert got == want


def test_probe_stops_route_recording():
    got = P.record()
    assert got["after"] and all(stopped and not keep for _, stopped, keep in got["after"])
