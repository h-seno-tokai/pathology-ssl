"""多頭の注意．自己注意（q，k，v を 1 つの線形層に融合）と cross-attention（q と，k と v を融合した kv）．

融合した線形層は属性 ``fused`` に射影の数を持ち，``xavier_init`` は射影ごとに分けて初期化する．
回す型の位置（``pathssl.nn.pos.rope2d``）は，(cos, sin) の表を受け取って query と key を回す．
``parts`` は forward と同じ計算の query，key，value を返す（注意の重みを取り出す解析 ``pathssl.analysis.attention`` が使う）．
"""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from pathssl.nn.pos.rope2d import RopeTables, apply_rope


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, bias: bool = True):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=bias)
        self.qkv.fused = 3  # xavier_init で q，k，v ごとに初期化する
        self.proj = nn.Linear(dim, dim, bias=bias)

    def parts(self, x: Tensor, rope: RopeTables | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """(q, k, v)．どれも (B, 頭, N, dim / 頭)．"""
        b, n, c = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        if rope is not None:  # 全トークンの query と key を各自の座標で回す
            q, k = apply_rope(q, rope), apply_rope(k, rope)
        return q, k, v

    def forward(self, x: Tensor, rope: RopeTables | None = None) -> Tensor:
        b, n, c = x.shape
        q, k, v = self.parts(x, rope)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class CrossAttention(nn.Module):
    """query (B, Nq, dim) から記憶 (B, Nm, kv_dim) への多頭の cross-attention．"""

    def __init__(self, dim: int, kv_dim: int, heads: int, bias: bool = True):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim, bias=bias)
        self.kv = nn.Linear(kv_dim, 2 * dim, bias=bias)
        self.kv.fused = 2  # xavier_init で k と v ごとに初期化する
        self.proj = nn.Linear(dim, dim, bias=bias)

    def parts(self, x: Tensor, mem: Tensor, rope_q: RopeTables | None = None,
              rope_k: RopeTables | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """(q, k, v)．q は (B, 頭, Nq, dim / 頭)，k と v は (B, 頭, Nm, dim / 頭)．"""
        b, n, c = x.shape
        m, h = mem.shape[1], self.heads
        q = self.q(x).view(b, n, h, c // h).transpose(1, 2)
        k, v = self.kv(mem).view(b, m, 2, h, c // h).permute(2, 0, 3, 1, 4)
        if rope_q is not None:
            q = apply_rope(q, rope_q)
        if rope_k is not None:
            k = apply_rope(k, rope_k)
        return q, k, v

    def forward(self, x: Tensor, mem: Tensor, rope_q: RopeTables | None = None,
                rope_k: RopeTables | None = None) -> Tensor:
        """rope_q，rope_k は query と記憶の RoPE の (cos, sin)（回す型の位置のときだけ．query と key を回す）．"""
        b, n, c = x.shape
        q, k, v = self.parts(x, mem, rope_q, rope_k)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(b, n, c))
