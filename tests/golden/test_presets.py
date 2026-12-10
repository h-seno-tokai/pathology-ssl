"""プリセットの表 ``PRESETS``（``pathssl.backbone``）の全体を基準（``tests/golden/presets.json``）と比べる．"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

PRESETS_FILE = Path(__file__).resolve().parent / "presets.json"


def _plain(x):
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: _plain(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    return x


def test_presets_table():
    from pathssl.backbone import PRESETS

    want = json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
    got = json.loads(json.dumps({k: _plain(v) for k, v in PRESETS.items()}))
    assert got == want
