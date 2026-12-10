"""隠し方と予測する位置の選び方（numpy と torch だけに依る．nn・backbone・手法・学習器を読まない）．

- ``blocks``: 隠し方の本体（iBOT のブロック，I-JEPA の multi-block，CAPI の逆ブロック＋roll と，その公開コードの形，SimMIM の無作為の塊＋roll，
  市松，BEiT 型の長方形でちょうどの枚数＋roll）．
- ``registry``: 名前 → 1 バッチぶんの隠し方の生成器（``MASKS``，``make_masks``，``check_masks``）．
- ``select``: 予測する数の式（``N_PRED``）と，隠した中から予測する位置の選び方（``SELECTORS``）．
"""

from pathssl.masking.blocks import (beit_mask_exact, beit_masks, block_mask, checkerboard_masks, ibot_masks, inverse_block_masks,
                                   inverse_block_masks_capi, multiblock_masks, random_square_masks)
from pathssl.masking.registry import (ARG_TYPES, MASKS, MaskKind, check_masks, make_masks, mask_args, mask_kind,
                                     register_mask)
from pathssl.masking.select import (N_PRED, SELECTORS, n_pred, register_n_pred, register_selector, select_queries)

__all__ = ["ARG_TYPES", "MASKS", "N_PRED", "SELECTORS", "MaskKind", "beit_mask_exact", "beit_masks", "block_mask", "checkerboard_masks", "check_masks", "ibot_masks", "inverse_block_masks",
           "inverse_block_masks_capi",
           "make_masks", "mask_args", "mask_kind", "multiblock_masks", "n_pred", "random_square_masks", "register_mask", "register_n_pred",
           "register_selector", "select_queries"]
