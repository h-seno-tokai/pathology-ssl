"""位置の部品．backbone が作り，predictor にそのまま渡す．

部品は 2 つの型のどちらか（属性 ``additive``）:

- 足す型（``additive`` が真）: トークンに位置埋め込みを足す．``learned``（``LearnedPos``．学習する絶対位置）．
- 回す型（``additive`` が偽）: 自己注意と cross-attention の query と key を各自の座標で回す．``rope2d``（``Rope2D``．
  CAPI の公開コードの 2 次元の RoPE．既定）．

固定の sin-cos（``sincos``）は予測器の位置に使う（``pathssl.nn.pos.sincos``）．
"""

from pathssl.nn.pos.learned import LearnedPos
from pathssl.nn.pos.rope2d import (CLS_COORDS, PATCH_COORDS, REGISTER_COORDS, Rope2D, RopeTables, apply_rope,
                                  base_register_coords, grid_coords, pixel_grid_coords, rope_freqs, rope_tables,
                                  rotate_half, select_rows, token_coords)

POS_KINDS = ("learned", "rope2d")  # backbone の位置の入れ方（設定の model.pos）

__all__ = ["CLS_COORDS", "PATCH_COORDS", "POS_KINDS", "REGISTER_COORDS", "LearnedPos", "Rope2D", "RopeTables", "apply_rope",
           "base_register_coords", "grid_coords", "pixel_grid_coords", "rope_freqs", "rope_tables", "rotate_half",
           "select_rows", "token_coords"]
