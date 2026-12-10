"""隠し方 ``ibot_squares``: DINO の大きいクロップ 2 枚を確率 prob で隠し，隠すクロップには ``random_squares`` と同じ番号を隠す．"""

import numpy as np
import pytest

from pathssl.masking.blocks import random_square_masks
from pathssl.masking.registry import MASKS, check_masks, make_masks


def test_registered_for_dino():
    mk = check_masks("ibot_squares", {"prob": 0.5, "mask_ratio": 0.5, "block_size": 4, "roll": True}, ("masks",))
    assert mk.keys == ("masks",)
    assert MASKS["ibot_squares"].args == ("prob", "mask_ratio", "block_size", "roll")


@pytest.mark.parametrize("grid", [14, 16])
@pytest.mark.parametrize("prob", [1.0, 0.5])
def test_same_as_random_squares(grid, prob):
    b, args = 64, {"mask_ratio": 0.5, "block_size": 4, "roll": True}
    out = make_masks("ibot_squares", {"prob": prob, **args}, np.random.default_rng(3), b, grid)["masks"].numpy()
    assert out.shape == (b, 2, grid * grid) and out.dtype == bool
    rng = np.random.default_rng(3)
    _, hid = random_square_masks(rng, 2 * b, grid=grid, **args)
    on = rng.random(2 * b) < prob
    ref = np.zeros((2 * b, grid * grid), dtype=bool)
    for i, h in enumerate(hid):
        ref[i, h] = on[i]
    assert (out.reshape(2 * b, -1) == ref).all()
    n = out.reshape(2 * b, -1).sum(-1)
    assert set(n.tolist()) <= {0, round(grid * grid * 0.5)}  # 隠さないか，ちょうど 50% を隠す
    if prob == 1.0:
        assert (n > 0).all()
    else:
        assert 0 < (n > 0).mean() < 1
