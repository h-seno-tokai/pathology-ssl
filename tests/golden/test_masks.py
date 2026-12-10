"""隠し方の生成器と，DataLoader のワーカー 2 つで読む TrainStream の隠し方・再開が，回帰の基準と
ビット単位で同じ．"""

from __future__ import annotations

import json

from tests.support import golden_masks as M


def test_mask_generators_match_golden():
    want = json.loads(M.MASKS_FILE.read_text(encoding="utf-8"))["generators"]
    assert json.loads(json.dumps(M.generator_records())) == want


def test_train_stream_with_two_workers_matches_golden():
    want = json.loads(M.MASKS_FILE.read_text(encoding="utf-8"))["streams"]
    assert json.loads(json.dumps(M.stream_records())) == want
