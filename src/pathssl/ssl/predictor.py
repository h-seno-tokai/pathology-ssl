"""I-JEPA の系譜の予測器．自己注意の細い ViT（I-JEPA，V-JEPA 2.1）と，cross-attention だけの予測器（CAPI）．

- I-JEPA の予測器は，位置を格子の上のパッチの番号（行 × grid + 列．ViT のパッチの並びと同じ）で受け取り，
  固定の 2 次元 sin-cos の位置埋め込みを足す．予測する位置には，学習する隠し用のトークン（1 つのベクトル）にその位置の
  位置埋め込みを足して置く．
- CAPI 型（``CrossPredictor``）の位置は，位置の部品（``pos``）で受け取る: backbone が ``rope2d`` なら backbone の RoPE の
  部品をそのまま使い（``RopeCrossPos``），cross-attention の query と key を回す．学習する絶対位置の backbone と組で使う
  足す型の位置（sin-cos，encoder の位置埋め込み）は ``pathssl.ssl.cross_pos``．
- encoder の CLS と register の出力（``prefix``）は位置を持たないので，位置埋め込みを足さずに先頭に並べる．
- 自己注意のブロックは backbone と同じ pre-LN の ``Block``（LayerScale の初期値は 1）．
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from pathssl.backbone.vit import ViTSpec, make_pos
from pathssl.nn.attention import CrossAttention
from pathssl.ssl.cross_pos import cross_pos
from pathssl.nn.block import Block
from pathssl.nn.droppath import drop_residual
from pathssl.nn.init import trunc_normal_init, xavier_init
from pathssl.nn.mlp import MLP
from pathssl.nn.norm import LN_EPS, RMS_EPS, make_norm
from pathssl.nn.pos import POS_KINDS
from pathssl.nn.pos.rope2d import Rope2D, RopeTables, select_rows
from pathssl.nn.pos.sincos import sincos_2d
from pathssl.ssl.heads import L2NormLinear


def gather_tokens(x: Tensor, idx: Tensor) -> Tensor:
    """パッチの列 x (B, N, D) から，画像ごとの番号 idx (B, ...) の位置をとる (B, ..., D)．"""
    b, d = x.shape[0], x.shape[-1]
    flat = idx.reshape(b, -1)
    out = torch.gather(x, 1, flat.unsqueeze(-1).expand(-1, -1, d))
    return out.reshape(*idx.shape, d)


def stack_layers(layers: Sequence[Tensor], norm: nn.Module | None = None) -> Tensor:
    """ブロックの出力の列（それぞれ (..., D)）を正規化して最後の次元で連結する (..., D × L)．

    深い層の監督（V-JEPA 2.1）で，予測器の入力にする．norm を与えなければパラメータのない LayerNorm をかける．
    """
    d = layers[0].shape[-1]
    if norm is None:
        return torch.cat([F.layer_norm(h, (d,), eps=LN_EPS) for h in layers], dim=-1)
    return torch.cat([norm(h) for h in layers], dim=-1)


_init_weights = trunc_normal_init


def _mlp(dim: int, hidden: int, bias: bool = True):
    """ブロックの FFN を作る関数（dense の MLP）．"""
    return lambda: MLP(dim, hidden, bias=bias)


class Predictor(nn.Module):
    """I-JEPA の予測器．context の encoder の出力と予測する位置の隠し用のトークンを 1 つの列にして，自己注意のブロックに通す．

    入力の次元 enc_dim × n_layers_in を，n_layers_in = 1 なら線形で，n_layers_in > 1（深い層の監督）なら
    2 層の MLP（中間は enc_dim）で dim にする．出力は LayerNorm と線形で enc_dim × n_layers_out に戻す．
    """

    def __init__(self, enc_dim: int = 384, dim: int = 192, depth: int = 6, heads: int = 6, grid: int = 14,
                 n_layers_in: int = 1, n_layers_out: int = 1, mlp_ratio: float = 4.0):
        super().__init__()
        self.grid = grid
        d_in = enc_dim * n_layers_in
        if n_layers_in > 1:
            self.embed = nn.Sequential(nn.Linear(d_in, enc_dim), nn.GELU(), nn.Linear(enc_dim, dim))
        else:
            self.embed = nn.Linear(d_in, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_buffer("pos_embed", sincos_2d(dim, grid), persistent=False)
        hidden = int(dim * mlp_ratio)
        self.blocks = nn.ModuleList([Block(dim, heads, _mlp(dim, hidden), 1.0, "pre") for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=LN_EPS)
        self.head = nn.Linear(dim, enc_dim * n_layers_out)
        # 真なら，勾配を計算する順伝播でブロックの途中の値を残さず，逆伝播のときに計算し直す（activation checkpointing）
        self.checkpointing = False
        _init_weights(self)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(self, ctx: Tensor, ctx_idx: Tensor, tgt_idx: Tensor, prefix: Tensor | None = None,
                return_context: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        """context の encoder の出力 ctx (B, Nc, enc_dim × n_layers_in) とその位置 ctx_idx (B, Nc) から，
        位置 tgt_idx (B, Nt) の encoder の出力を予測する (B, Nt, enc_dim × n_layers_out)．

        tgt_idx が (B, T, Nt) なら，context を T 回繰り返して T 個の目標を (B × T) のバッチで 1 回に通し，
        (B, T, Nt, ·) を返す（目標のブロックどうしは互いに見えない）．
        prefix (B, P, enc_dim × n_layers_in) は CLS と register の encoder の出力（位置埋め込みを足さない）．
        return_context なら，context の位置の出力 (B, Nc, ·)（T 個なら (B, T, Nc, ·)）も返す（V-JEPA 2.1 の context の損失）．
        """
        x = self.embed(ctx) + self.pos_embed[ctx_idx]
        parts = [] if prefix is None else [self.embed(prefix).to(x.dtype)]
        parts.append(x)
        multi = tgt_idx.dim() == 3
        b, nc = ctx_idx.shape
        if multi:
            t, nt = tgt_idx.shape[1:]
            parts = [p.repeat_interleave(t, dim=0) for p in parts]
            tgt_idx = tgt_idx.reshape(b * t, nt)
        nt = tgt_idx.shape[1]
        parts.append((self.mask_token + self.pos_embed[tgt_idx]).to(x.dtype))
        z = torch.cat(parts, dim=1)
        for blk in self.blocks:
            z = checkpoint(blk, z, use_reentrant=False) if self.checkpointing and torch.is_grad_enabled() else blk(z)
        z = self.head(self.norm(z))
        out = z[:, -nt:]
        ctx_out = z[:, -nt - nc:-nt]
        if multi:
            out = out.reshape(b, t, nt, -1)
            ctx_out = ctx_out.reshape(b, t, nc, -1)
        return (out, ctx_out) if return_context else out


class CrossBlock(nn.Module):
    """query の LN → cross-attention（記憶の側にも LN）→ 残差，LN → MLP → 残差．自己注意と LayerScale は持たない．

    capi なら CAPI の公開コードの decoder のブロックに合わせる: 正規化は RMSNorm で，記憶の側には正規化をかけない
    （encoder の最後の正規化の出力をそのまま見る），線形層の bias なし．drop_path > 0 なら，勾配を計算する学習の forward で
    2 つの副層に stochastic depth をかける（選んだ画像の記憶だけを見る）．
    """

    def __init__(self, dim: int, kv_dim: int, heads: int, mlp_hidden: int, capi: bool = False, drop_path: float = 0.0):
        super().__init__()
        kind = "rmsnorm" if capi else "layernorm"
        self.norm_q = make_norm(dim, kind)
        self.norm_kv = nn.Identity() if capi else nn.LayerNorm(kv_dim, eps=LN_EPS)
        self.attn = CrossAttention(dim, kv_dim, heads, bias=not capi)
        self.norm2 = make_norm(dim, kind)
        self.mlp = MLP(dim, mlp_hidden, bias=not capi)
        self.drop_path = float(drop_path)

    def forward(self, x: Tensor, mem: Tensor, rope_q: RopeTables | None = None,
                rope_k: RopeTables | None = None) -> Tensor:
        if self.drop_path and self.training and torch.is_grad_enabled():
            def attn(h: Tensor, rows: Tensor) -> Tensor:  # RoPE の表が画像ごとなら（記憶の register の座標），選んだ画像の行を取る
                return self.attn(self.norm_q(h), self.norm_kv(mem.index_select(0, rows)), select_rows(rope_q, rows),
                                 select_rows(rope_k, rows))

            x = drop_residual(x, attn, self.drop_path)
            return drop_residual(x, lambda h, _: self.mlp(self.norm2(h)), self.drop_path)
        x = x + self.attn(self.norm_q(x), self.norm_kv(mem), rope_q, rope_k)
        return x + self.mlp(self.norm2(x))


# CAPI 型の predictor の位置の入れ方（設定の pred_pos）．rope2d は backbone の model.pos: rope2d と組で使う．
# sincos と encoder は学習する絶対位置の backbone と組で使う（部品は pathssl.ssl.cross_pos）
PRED_POS = ("sincos", "encoder", "rope2d")


class CrossPos(Protocol):
    """CAPI 型の predictor（``CrossPredictor``）の位置の部品の共通の形．

    - ``kind``（設定の ``pred_pos`` の値），``additive``（足す型か．偽なら query と key を回す），``pos_mem``
      （memory にも位置を足すか）．
    - ``cross_inputs(mask_token, mem, tgt_idx, prefix, mem_idx=, pos=, q_coords=, k_coords=)``: predictor の forward の
      (query, 記憶, query の RoPE の表, key の RoPE の表)．足す型では表は None．
    - ``pool_inputs(mask_token, prefix, patch, pos=, q_coords=, k_coords=)``: 評価の束ね方（``CrossPredictor.pool``）の同じもの．
    - ``forward_kwargs(backbone, x, keep, query, o, grad)``: 学習の forward で predictor に渡す位置の引数．
    - ``pool_kwargs(backbone, x, coords, device)``: backbone の readout（``ViT.forward``）が pool に渡す引数．
    """

    kind: str
    additive: bool
    pos_mem: bool

    def cross_inputs(self, mask_token, mem, tgt_idx, prefix, mem_idx=None, pos=None, q_coords=None, k_coords=None): ...

    def pool_inputs(self, mask_token, prefix, patch, pos=None, q_coords=None, k_coords=None): ...

    def forward_kwargs(self, backbone, x, keep, query, o, grad) -> dict: ...

    def pool_kwargs(self, backbone, x, coords, device) -> dict: ...


def pred_pos_of(j: dict, model_pos: str) -> str:
    """設定の ``jepa`` の節から CAPI 型の predictor の位置の入れ方を読む．``model_pos`` は backbone の ``model.pos``
    （``ViTSpec.pos``）．``model.pos: rope2d`` と ``pred_pos: rope2d`` は組で使い，片方だけなら止める．
    null か，ほかの値なら止める．"""
    if model_pos not in POS_KINDS:
        raise ValueError(f"model.pos は {POS_KINDS} のどれか: {model_pos!r}")
    v = j.get("pred_pos")
    if v not in PRED_POS:
        raise ValueError(f"pred_pos は {PRED_POS} のどれか: {v!r}")
    if (v == "rope2d") != (model_pos == "rope2d"):
        raise ValueError(f"model.pos: rope2d と pred_pos: rope2d は組で与える（model.pos {model_pos!r}，"
                         f"pred_pos {v!r}）")
    return v


def pred_pos_mem_of(j: dict, model_pos: str) -> bool | None:
    """設定の ``pred_pos_mem`` を読む: ``pred_pos`` が encoder なら true か false を必ず与える（null は止める），sincos と
    rope2d なら null（sincos は memory に常に sin-cos を足し，rope2d は位置を足さないので意味を持たない．与えたら止める）．
    ``model_pos`` は ``pred_pos_of`` と同じ．"""
    pos = pred_pos_of(j, model_pos)
    v = j.get("pred_pos_mem")
    if pos == "encoder":
        if not isinstance(v, bool):
            raise ValueError(f"pred_pos が encoder のときは pred_pos_mem を true か false で与える（既定値は置いていない）: {v!r}")
        return v
    if v is not None:
        raise ValueError(f"pred_pos_mem は pred_pos が encoder のときだけ与える（sincos と rope2d では null）: {v!r}")
    return None


def pred_pos_grad_of(j: dict, model_pos: str) -> bool | None:
    """``pred_pos_grad`` を読む: ``pred_pos`` が encoder なら true か false を必ず与える（null は止める．既定値は置いていない），
    sincos と rope2d なら null にする（意味を持たないので，与えたら止める）．``model_pos`` は ``pred_pos_of`` と同じ．
    false なら，predictor が足す encoder の位置埋め込み（query と，``pred_pos_mem`` が真なら memory に足す分）を切り離し，
    その位置を通って ``pos_embed`` に来る勾配を止める（predictor の損失が encoder の出力を通って ``pos_embed`` に届く勾配と，
    encoder の forward からの勾配はそのまま）．"""
    pos = pred_pos_of(j, model_pos)
    g = j.get("pred_pos_grad")
    if pos == "encoder":
        if not isinstance(g, bool):
            raise ValueError(f"pred_pos が encoder のときは pred_pos_grad を true か false で与える（既定値は置いていない）: {g!r}")
        return g
    if g is not None:
        raise ValueError(f"pred_pos_grad は pred_pos が encoder のときだけ与える（sincos と rope2d では null）: {g!r}")
    return None


class RopeCrossPos(nn.Module):
    """CAPI 型の predictor の回す型の位置: backbone の RoPE の部品（``Rope2D``）をそのまま使う（CAPI の公開コードと同じく
    位置埋め込みを足さず，cross-attention の query（mask_token だけ．予測する位置の座標）と key（記憶の全トークン．register を
    含み，encoder と同じ座標）を回す）．部品の共通の形は ``CrossPos``．"""

    kind = "rope2d"
    additive = False
    pos_mem = False

    def __init__(self, rope: Rope2D):
        super().__init__()
        self.rope = rope

    def cross_inputs(self, mask_token: Tensor, mem: Tensor, tgt_idx: Tensor, prefix: Tensor | None, mem_idx=None,
                     pos=None, q_coords=None, k_coords=None):
        shape = tgt_idx.shape
        if q_coords is None or k_coords is None:
            raise ValueError("pred_pos が rope2d のときは q_coords と k_coords を与える")
        if mem_idx is not None or pos is not None:
            raise ValueError("pred_pos が rope2d のときは mem_idx と pos を与えない（位置は座標で回す）")
        if prefix is not None:
            mem = torch.cat([prefix.to(mem.dtype), mem], dim=1)
        nq = math.prod(shape[1:])
        if q_coords.shape[-2] != nq or k_coords.shape[-2] != mem.shape[1]:
            raise ValueError(f"座標の数が合わない: query {q_coords.shape[-2]} と {nq}，key {k_coords.shape[-2]} と {mem.shape[1]}")
        rq, rk = self.rope.tables(q_coords), self.rope.tables(k_coords)
        return mask_token.expand(shape[0], nq, -1), mem, rq, rk

    def pool_inputs(self, mask_token: Tensor, prefix: Tensor, patch: Tensor, pos=None, q_coords=None, k_coords=None):
        b, n, _ = patch.shape
        dt = patch.dtype
        if q_coords is None or k_coords is None or pos is not None:
            raise ValueError("pred_pos が rope2d のときは q_coords と k_coords だけを与える")
        mem = torch.cat([prefix.to(dt), patch], dim=1)
        if q_coords.shape[-2] != n or k_coords.shape[-2] != mem.shape[1]:
            raise ValueError(f"座標の数が合わない: query {q_coords.shape[-2]} と {n}，key {k_coords.shape[-2]} と {mem.shape[1]}")
        q = mask_token.to(dt).expand(b, n, -1)
        return q, mem, self.rope.tables(q_coords), self.rope.tables(k_coords)

    def _grid(self, backbone, x: Tensor, device) -> Tensor:
        """画像 x の格子のパッチの座標（backbone の RoPE の部品と同じ取り方．``Rope2D.patch_coords``）．"""
        rope = backbone.rope
        if rope is None or rope.setting() != self.rope.setting():
            raise ValueError("predictor の RoPE の部品が backbone のものと座標の取り方か周波数が違う")
        p = backbone.spec.patch
        return self.rope.patch_coords(x.shape[-2] // p, x.shape[-1] // p, device=device)

    def forward_kwargs(self, backbone, x: Tensor, keep: Tensor, query: Tensor, o: dict, grad: bool | None) -> dict:
        """予測する位置 query の座標と，student の encoder が回した記憶の座標（register を含む ``o["coords"]``）．どちらも
        student の画像 x の格子の座標（query と keep は生徒の格子の番号）．"""
        g = self._grid(backbone, x, query.device)
        return {"q_coords": g[query.reshape(query.shape[0], -1).long()], "k_coords": o["coords"]}

    def pool_kwargs(self, backbone, x: Tensor, coords: Tensor | None, device) -> dict:
        """query は全パッチの位置，key は encoder と同じ座標（register を含む）．"""
        return {"q_coords": self._grid(backbone, x, device).unsqueeze(0), "k_coords": coords}


class CrossPredictor(nn.Module):
    """CAPI の予測器．予測する位置の隠し用のトークンが，encoder の出力だけを cross-attention で見る．

    query どうしは互いに見ないので，各位置の予測は独立で，予測する位置を何個でも 1 回で通せる．
    最後に LayerNorm とクラスタへの線形（n_out 個の logit）．
    位置は位置の部品 ``pos`` で入れる（既定は backbone の RoPE の部品を包む ``RopeCrossPos``．足す型の sin-cos と
    encoder の位置埋め込みは ``pathssl.ssl.cross_pos``）．``pred_pos`` はその種類（設定の ``pred_pos`` の値）．

    ``pool`` は評価に使う画像全体の表現（CAPI の 4.4 節）．

    capi なら CAPI の公開コードに合わせる: ブロックは ``CrossBlock`` の capi の形，最後の正規化は重みを持たない RMSNorm，
    クラスタへの head は ``L2NormLinear``（入力を長さ 1 に正規化し，重みを正規化した bias のない線形），線形層の初期化は
    xavier_uniform（head は除く）．``pool`` の最後の正規化も重みを持たない RMSNorm にする．
    """

    def __init__(self, enc_dim: int = 384, dim: int = 384, depth: int = 6, heads: int = 6, grid: int = 14,
                 n_out: int = 4096, mlp_ratio: float = 4.0, capi: bool = False, drop_path: float = 0.0, *,
                 pos: CrossPos, head_train_g: bool = True):
        super().__init__()
        if isinstance(pos, RopeCrossPos) and pos.rope.head_dim != dim // heads:
            raise ValueError(f"predictor の注意のヘッドの次元 {dim // heads} が RoPE の部品の {pos.rope.head_dim} と違う")
        self.grid = grid
        self.capi = capi
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = pos  # 位置の部品（RoPE の部品と表は保存しない）
        hidden = int(dim * mlp_ratio)
        self.blocks = nn.ModuleList([CrossBlock(dim, enc_dim, heads, hidden, capi, drop_path) for _ in range(depth)])
        if capi:
            self.norm = make_norm(dim, "rmsnorm", affine=False)
            xavier_init(self)
            # 初期化は L2NormLinear のもの（CAPI と同じ）．head_train_g が偽なら g を 1 に固定する（logit は cos）
            self.head = L2NormLinear(dim, n_out, train_g=head_train_g)
        else:
            self.norm = nn.LayerNorm(dim, eps=LN_EPS)
            self.head = nn.Linear(dim, n_out)
            _init_weights(self)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    @property
    def pred_pos(self) -> str:
        return self.pos.kind

    @property
    def pos_mem(self) -> bool:
        return self.pos.pos_mem

    @property
    def rope(self) -> bool:
        return not self.pos.additive

    def forward(self, mem: Tensor, tgt_idx: Tensor, mem_idx: Tensor | None = None,
                prefix: Tensor | None = None, return_feat: bool = False,
                pos: Tensor | None = None, q_coords: Tensor | None = None,
                k_coords: Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
        """encoder の見えるパッチの出力 mem (B, Nv, enc_dim) を見て，位置 tgt_idx (B, ...) のクラスタの logit (B, ..., n_out)．

        prefix (B, P, enc_dim) は CLS と register の出力．位置の引数は位置の部品の ``forward_kwargs`` が決める:
        ``rope2d`` では q_coords（予測する位置の座標 (B か 1, Q, 2)．Q は tgt_idx の 2 次元目以降の数）と k_coords（記憶
        [prefix, mem] の座標 (B か 1, P + Nv, 2)．encoder の出力の ``coords``）を必ず与え，mem_idx と pos は与えない．
        足す型の位置（``sincos``，``encoder``）の mem_idx（見えるパッチの位置 (B, Nv)）と pos（encoder の位置埋め込みのパッチの
        部分）は ``pathssl.ssl.cross_pos``．
        return_feat なら，head に入れる前の最後の正規化の出力 (B, ..., dim) も返す（logit, 特徴）．
        """
        shape = tgt_idx.shape
        q, mem, rq, rk = self.pos.cross_inputs(self.mask_token, mem, tgt_idx, prefix, mem_idx=mem_idx, pos=pos,
                                               q_coords=q_coords, k_coords=k_coords)
        for blk in self.blocks:
            q = blk(q, mem, rq, rk)
        feat = self.norm(q)
        logits = self.head(feat).reshape(*shape, -1)
        return (logits, feat.reshape(*shape, -1)) if return_feat else logits

    def pool(self, prefix: Tensor, patch: Tensor, pos: Tensor | None = None, q_coords: Tensor | None = None,
             k_coords: Tensor | None = None) -> Tensor:
        """画像全体の表現 (B, dim)．CAPI の 4.4 節（公開コードの ``EncoderDecoder.forward`` と同じ手順）．

        隠さない画像の encoder の出力（CLS と register の ``prefix`` (B, P, enc_dim)，パッチ ``patch`` (B, N, enc_dim)．
        最後の正規化の後）を記憶にし，全パッチの位置に置いた隠し用のトークンを最初のブロック（cross-attention と MLP）
        だけに通し，パラメータのない LayerNorm（capi は RMSNorm．公開コードの dec_norm）をかけて位置の上で平均する．
        ``rope2d`` は query を q_coords（全パッチの位置の座標 (B か 1, N, 2)）で，記憶の key を k_coords（encoder と同じ
        [prefix, patch] の座標 (B か 1, P + N, 2)）で回す（補間は要らず，正方でない格子も扱える）．足す型の位置は
        ``pathssl.ssl.cross_pos``（N が学習の格子と違えば，正方の格子に限り sin-cos を双三次補間する）．
        """
        q, mem, rq, rk = self.pos.pool_inputs(self.mask_token, prefix, patch, pos=pos, q_coords=q_coords,
                                              k_coords=k_coords)
        q = self.blocks[0](q, mem, rq, rk)
        if self.capi:
            return F.rms_norm(q.float(), (q.shape[-1],), eps=RMS_EPS).mean(1)
        return F.layer_norm(q.float(), (q.shape[-1],), eps=LN_EPS).mean(1)


def capi_predictor(width: int, grid: int, j: dict, capi: bool = False, drop_path: float = 0.0, *,
                   spec: ViTSpec, rope: Rope2D | None = None) -> CrossPredictor:
    """CAPI 型の predictor（学習と同じ構成）．束ねた表現の次元を backbone の幅にそろえるため，``pred_dim`` は幅と同じに限る．
    capi と drop_path は backbone の構成（``ViTSpec``）に従わせる．``j`` の ``fix_head_g`` が真なら head の g を 1 に固定する．``spec`` は backbone の ``ViTSpec``（必ず与える．
    幅と格子は width と grid と同じ）．位置の入れ方は ``pred_pos_of``: backbone が rope2d なら，backbone の RoPE の部品
    ``rope``（``ViT.rope``）をそのまま使う（与えなければ spec から同じものを作る）．"""
    dim = int(j["pred_dim"])
    if dim != width:
        raise ValueError(f"CAPI 型の predictor の幅 {dim} が backbone の幅 {width} と違う")
    if (spec.width, spec.grid) != (width, grid):
        raise ValueError(f"backbone の (幅, 格子) {(spec.width, spec.grid)} が {(width, grid)} と違う")
    model_pos = spec.pos
    kind = pred_pos_of(j, model_pos)
    if kind == "rope2d":
        own = make_pos(spec)
        if rope is not None and rope.setting() != own.setting():
            raise ValueError("与えた RoPE の部品が backbone の構成（spec）の座標の取り方か周波数と違う")
        pos = RopeCrossPos(rope if rope is not None else own)
    else:
        pos = cross_pos(kind, dim, width, grid, pos_mem=bool(pred_pos_mem_of(j, model_pos)))
    fix_g = bool(j.get("fix_head_g"))
    if fix_g and not capi:
        raise ValueError("fix_head_g は CAPI の形の head（L2NormLinear．CAPI の形の backbone）だけ")
    return CrossPredictor(width, dim, int(j["pred_depth"]), int(j["pred_heads"]), grid, n_out=int(j["n_clusters"]),
                          capi=capi, drop_path=drop_path, pos=pos, head_train_g=not fix_g)
