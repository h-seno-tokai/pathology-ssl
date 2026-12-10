"""途中の評価の MoE の振り分けの記録が回帰の基準と同じで，評価の後に記録が止まる．"""

from __future__ import annotations

import os

from tests.support import golden_probe as P


def _tolerant() -> bool:
    return os.environ.get("PATHSSL_GOLDEN_TOLERANT") == "1" and os.environ.get("PATHSSL_GOLDEN_STRICT") != "1"


def test_probe_routes_match_golden():
    want = P.read()
    got = P.record()
    if _tolerant():
        # 近さで比べるとき（基準と CPU が違う環境）は，平均（means）のハッシュを比べない．平均は和の順序で末尾がずれ，
        # ハッシュでは近さを測れない．振り分け（routes）と特徴（features）のハッシュは比べる．
        want.pop("means")
        got.pop("means")
    assert got == want


def test_probe_stops_route_recording():
    got = P.record()
    assert got["after"] and all(stopped and not keep for _, stopped, keep in got["after"])
