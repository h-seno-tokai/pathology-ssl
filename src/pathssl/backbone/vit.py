"""ViT の backbone．FFN は dense か DeepSeekMoE 型の MoE（``moe_blocks`` に挙げたブロック）．

- トークンの並びは [CLS, register × R, パッチ × N]（``cls_token`` が偽なら CLS を持たず [register × R, パッチ × N]）．
- 位置（``pos``）: ``learned`` は学習する絶対位置で，CLS とパッチにだけ足し，register には足さない．224×224（14×14 パッチ）の
  位置埋め込みを，96×96（6×6）などでは双三次補間して使う．``rope2d`` は CAPI の公開コードの 2 次元の RoPE
  （``pathssl.nn.pos.rope2d``）で，位置埋め込みを持たず，自己注意の全トークン（CLS，register，パッチ）の query と key を
  各自の座標で回す．CLS を持つ backbone では ``rope_cls_coords`` で CLS の座標を決める（``center``: 画像ごとのパッチの
  座標の範囲の中心，``origin``: 原点．CLS を持たない backbone では None）．パッチの座標は ``rope_coords``: ``unit``
  （公開コードと同じ．格子の各軸を [0, 1] に正規化したもの）か ``pixel``（パッチの中心の画素の位置 ÷ ``rope_ref_size``．入力の大きさでは割らない）．register の座標は
  ``rope_register_coords``（edge なら単位正方形の 4 辺）で，``rope_scale_reg_to_visible`` なら画像ごとに見せたパッチ（``keep``）
  の座標の範囲に写す．周波数は ``rope_max_freq`` から ``rope_min_freq``（学習しない）．4 つの ``rope_*``（``ROPE_KEYS``）は
  rope2d のときに必ず与え，learned のときは None にする．``rope_coords`` が None の rope2d は ``unit``（キーを作る前の設定と
  同じ座標）．``rope_ref_size`` は ``pixel`` のときだけ与える．出力に ``coords``（トークン列の座標 (B か 1, P + N, 2)）を
  足す（CLS があれば先頭が CLS）．位置の部品は ``pos_enc`` で，CAPI 型の predictor にそのまま渡す（``rope``）．
- iBOT のためにパッチを隠すときは，位置埋め込みを足す前に，隠すパッチの埋め込みを学習する隠し用のトークンに置き換える
  （``mask_token`` が真のときだけ）．
- ブロックは pre-LN で，各ブロックの出力に LayerScale を掛ける（``use_layerscale``）．``norm="sandwich"`` では，さらに残差を
  足した後にも正規化をかける．
- 形の項目: ``norm_kind``（layernorm か rmsnorm．ブロックと最後の正規化），``final_norm_affine``（最後の正規化が重みを持つか），
  ``bias``（attention と MLP の線形層の bias．MoE のエキスパート，共有エキスパート，router はもともと bias を持たない），
  ``use_layerscale``，``cls_token``，``mask_token``，``init``（``trunc_normal``: 線形層を標準偏差 0.02 の切断正規分布，CLS と
  register を標準偏差 1e-6．``xavier``: CAPI の公開コードの形で，線形層を xavier_uniform（qkv は q，k，v ごと．MoE のエキスパートは
  1 個ごと），パッチの埋め込みの重みも xavier_uniform，register を標準偏差 0.02）．パッチの前に並ぶトークンの数 ``n_prefix`` は
  ``cls_token`` と ``registers`` から導く．
- ``forward(keep=...)`` では，位置埋め込みを足した後に，指定したパッチだけを残して処理する（I-JEPA 系の encoder）．
  ``forward(layers=...)`` では，指定したブロックの直後のトークン列も返す．
- 出力の ``cls`` は ``readout`` に従う（"cls" なら CLS のトークン，"mean" なら最後の正規化の後のパッチのトークンの平均，
  "pred" なら ``pooler``（CAPI の predictor．``pool(prefix, patch)`` と位置の部品 ``pos`` を持つ）で束ねた表現）．
  CLS のトークンは ``cls_token`` で返す．"pred" は評価のときに ``pooler`` を付けて使う．
- forward の間，FFN に入力のトークン列を知らせる（``pathssl.nn.ffn.forward_scope``．MoE の負荷を数えるトークンを決める）．
- ``drop_path`` > 0 なら，勾配を計算する学習の forward で stochastic depth をかける（CAPI の公開コードの ``EfficientResidual``
  と同じ形）: attention と FFN の副層ごとに独立に，バッチから ``int(B × (1 − drop_path))`` 枚（1 枚以上）を選んでその画像だけを
  副層に通し，残差に B / 選んだ枚数 を掛けて足す．飛ばした画像のトークンは MoE の負荷の記録に入らない．
- Recurrent Depth（``recurrent``）の backbone は ``pathssl.backbone.recurrent.RecurrentViT``（ブロックの通し方だけを差し替える）．
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from pathssl.nn.block import Block
from pathssl.nn.ffn import forward_scope
from pathssl.nn.ffn.dense import dense_ffn
from pathssl.nn.ffn.moe import MoEFFN, MoESpec, moe_layers, route_records, set_route_recording
from pathssl.nn.init import trunc_normal_init, xavier_init, xavier_init_extra
from pathssl.nn.norm import NORM_KINDS, make_norm
from pathssl.nn.pos import POS_KINDS, LearnedPos, Rope2D
from pathssl.nn.pos.rope2d import CLS_COORDS, PATCH_COORDS, REGISTER_COORDS, RopeTables

if TYPE_CHECKING:
    from pathssl.backbone.recurrent import RecurrentSpec

READOUTS = ("cls", "mean", "pred")
INITS = ("trunc_normal", "xavier")
ROPE_KEYS = ("rope_max_freq", "rope_min_freq", "rope_register_coords", "rope_scale_reg_to_visible")
# rope2d のときに選べる項目（rope_coords の None は unit．rope_ref_size は pixel のときだけ．rope_cls_coords は CLS を
# 持つ backbone では必ず与え，持たない backbone では None）．learned では None
ROPE_COORD_KEYS = ("rope_coords", "rope_ref_size", "rope_cls_coords")
@dataclass(frozen=True)
class ViTSpec:
    width: int = 384
    depth: int = 12  # 持つブロックの数（Recurrent Depth では前段＋共有＋後段）
    heads: int = 6
    mlp_ratio: float = 4.0
    patch: int = 16
    img_size: int = 224
    registers: int = 4
    layerscale: float = 1e-5  # LayerScale の初期値
    norm: str = "pre"  # "pre" | "sandwich"
    moe_blocks: tuple[int, ...] = ()
    moe: MoESpec = field(default_factory=MoESpec)
    recurrent: RecurrentSpec | None = None
    readout: str = "cls"  # 出力の cls: "cls"（CLS のトークン）| "mean"（パッチのトークンの平均）| "pred"（pooler で束ねる）
    norm_kind: str = "layernorm"  # 正規化の種類: "layernorm"（ε 1e-6）| "rmsnorm"（ε 1e-5）
    final_norm_affine: bool = True  # 最後の正規化が重みを持つか
    bias: bool = True  # attention と MLP の線形層の bias
    use_layerscale: bool = True  # 各副層の出力に LayerScale を掛けるか
    cls_token: bool = True  # CLS のトークンを持つか
    mask_token: bool = True  # iBOT の隠し用のトークンを持つか
    init: str = "trunc_normal"  # 初期化の方式: "trunc_normal" | "xavier"
    drop_path: float = 0.0  # stochastic depth の確率（全ブロックで同じ．attention と FFN の副層ごとに独立）
    pos: str = "learned"  # 位置の入れ方: "learned"（学習する絶対位置）| "rope2d"（CAPI の公開コードの 2 次元の RoPE）
    # rope2d のときだけ（必ず与える．learned では None）: 周波数の最大と最小，register の座標（edge | zeros），
    # register の座標を見せたパッチの座標の範囲に写すか
    rope_max_freq: float | None = None
    rope_min_freq: float | None = None
    rope_register_coords: str | None = None
    rope_scale_reg_to_visible: bool | None = None
    # rope2d のパッチの座標: "unit"（格子の各軸を [0, 1]）| "pixel"（パッチの中心の画素の位置 ÷ rope_ref_size）．
    # None は unit（キーを作る前の設定と同じ座標）．rope_ref_size は pixel のときだけ与える（unit と learned では None）
    rope_coords: str | None = None
    rope_ref_size: float | None = None
    # rope2d で CLS を持つ backbone の CLS の座標: "center"（画像ごとのパッチの座標の範囲の中心）| "origin"（原点．回さないのと
    # 同じ）．CLS を持たない backbone と learned では None
    rope_cls_coords: str | None = None

    @property
    def grid(self) -> int:
        return self.img_size // self.patch

    @property
    def n_prefix(self) -> int:
        """パッチの前に並ぶトークンの数（CLS と register）．"""
        return (1 if self.cls_token else 0) + self.registers


# backbone の形の項目の表
LAYOUT_KEYS = ("norm_kind", "final_norm_affine", "bias", "use_layerscale", "cls_token", "mask_token", "init")
# 既定の形（ViTSpec の既定値）
DEFAULT_LAYOUT: dict = {k: ViTSpec.__dataclass_fields__[k].default for k in LAYOUT_KEYS}
# CAPI の公開コードの backbone の形（RMSNorm，最後の正規化は重みなし，bias・LayerScale・CLS・隠し用のトークンなし，xavier）
CAPI_LAYOUT: dict = {"norm_kind": "rmsnorm", "final_norm_affine": False, "bias": False, "use_layerscale": False,
                     "cls_token": False, "mask_token": False, "init": "xavier"}
# capi_layout が見る項目（LayerScale はどちらの形でも選べる）
_FORM_KEYS = tuple(k for k in LAYOUT_KEYS if k != "use_layerscale")


def capi_layout(spec: ViTSpec) -> bool:
    """backbone が CAPI の公開コードの形（RMSNorm，最後の正規化は重みなし，bias・CLS・隠し用のトークンなし，xavier の初期化）か．
    CAPI 型の predictor の head の形をこれに合わせる．既定の形なら偽，どちらでもない組み合わせは止める（LayerScale は
    どちらの形でも選べる）．"""
    got = {k: getattr(spec, k) for k in _FORM_KEYS}
    if got == {k: CAPI_LAYOUT[k] for k in _FORM_KEYS}:
        return True
    if got == {k: DEFAULT_LAYOUT[k] for k in _FORM_KEYS}:
        return False
    raise ValueError(f"backbone の形が CAPI の形とも既定の形とも違う（predictor の形を決められない）: {got}")


def check_pos(spec: ViTSpec) -> None:
    """``pos`` と ``rope_*`` の組を確かめる（合わなければ ValueError．既定値で補わない）．"""
    if spec.pos not in POS_KINDS:
        raise ValueError(f"model.pos は {POS_KINDS} のどれか: {spec.pos!r}")
    given = {k: getattr(spec, k) for k in ROPE_KEYS}
    if spec.pos == "learned":
        bad = [k for k, v in given.items() if v is not None] + [k for k in ROPE_COORD_KEYS if getattr(spec, k) is not None]
        if bad:
            raise ValueError(f"model.pos が learned のときは model.{', model.'.join(bad)} を null にする")
        return
    missing = [k for k, v in given.items() if v is None]
    if missing:
        raise ValueError(f"model.pos が rope2d のときは model.{', model.'.join(missing)} を与える（既定値は置いていない）")
    if spec.cls_token:
        if spec.rope_cls_coords not in CLS_COORDS:
            raise ValueError(f"CLS を持つ backbone の rope2d は model.rope_cls_coords を {CLS_COORDS} のどれかにする"
                             f"（既定値は置いていない）: {spec.rope_cls_coords!r}")
    elif spec.rope_cls_coords is not None:
        raise ValueError(f"model.rope_cls_coords は CLS を持つ backbone だけ（CLS がなければ null）: {spec.rope_cls_coords!r}")
    if spec.recurrent is not None:
        raise NotImplementedError("rope2d は Recurrent Depth に対応していない")
    if (spec.width // spec.heads) % 4:
        raise ValueError(f"RoPE の注意のヘッドの次元は 4 の倍数: {spec.width // spec.heads}")
    if spec.registers % 4:
        raise ValueError(f"rope2d の register の数は 4 の倍数: {spec.registers}")
    if spec.rope_register_coords not in REGISTER_COORDS:
        raise ValueError(f"model.rope_register_coords は {REGISTER_COORDS} のどれか: {spec.rope_register_coords!r}")
    if not isinstance(spec.rope_scale_reg_to_visible, bool):
        raise ValueError(f"model.rope_scale_reg_to_visible は true か false: {spec.rope_scale_reg_to_visible!r}")
    if not 0 < float(spec.rope_min_freq) < float(spec.rope_max_freq):
        raise ValueError(f"model.rope_min_freq と rope_max_freq は 0 < 最小 < 最大: {spec.rope_min_freq}, {spec.rope_max_freq}")
    coords = rope_coords_of(spec)
    ref = spec.rope_ref_size
    if coords == "pixel":
        if ref is None:
            raise ValueError("model.rope_coords が pixel のときは model.rope_ref_size を与える（既定値は置いていない）")
        if isinstance(ref, bool) or not isinstance(ref, (int, float)) or not ref > 0:
            raise ValueError(f"model.rope_ref_size は正の数: {ref!r}")
    elif ref is not None:
        raise ValueError(f"model.rope_ref_size は model.rope_coords が pixel のときだけ与える（{coords} では null）: {ref!r}")


def rope_coords_of(spec: ViTSpec) -> str:
    """rope2d のパッチの座標の取り方（``rope_coords``．None はキーを作る前の設定と同じ ``unit``）．知らない値なら止める．"""
    v = "unit" if spec.rope_coords is None else spec.rope_coords
    if v not in PATCH_COORDS:
        raise ValueError(f"model.rope_coords は {PATCH_COORDS} のどれか: {spec.rope_coords!r}")
    return v


def make_pos(spec: ViTSpec) -> nn.Module:
    """backbone の位置の部品（``check_pos`` を通した spec から）．"""
    if spec.pos == "rope2d":
        return Rope2D(spec.width // spec.heads, spec.rope_max_freq, spec.rope_min_freq, spec.rope_register_coords,
                      spec.rope_scale_reg_to_visible, coords=rope_coords_of(spec), patch=spec.patch,
                      ref_size=spec.rope_ref_size, cls_coords=spec.rope_cls_coords)
    return LearnedPos(spec.grid, 1 if spec.cls_token else 0)


def make_ffn(spec: ViTSpec, moe: bool, dim: int, hidden: int) -> nn.Module:
    """ブロックの FFN（moe なら ``MoEFFN``，そうでなければ dense の MLP）．"""
    return MoEFFN(dim, spec.moe) if moe else dense_ffn(dim, hidden, bias=spec.bias)


class ViT(nn.Module):
    supports_recurrent = False  # Recurrent Depth のブロックの通し方を持つか（RecurrentViT）

    def __init__(self, spec: ViTSpec):
        super().__init__()
        if spec.readout not in READOUTS:
            raise ValueError(f"readout は {READOUTS} のどれか: {spec.readout!r}")
        if not spec.cls_token and spec.readout == "cls":
            raise ValueError("CLS を持たない（capi の）backbone では，readout は mean か pred")
        if spec.norm_kind not in NORM_KINDS:
            raise ValueError(f"norm_kind は {NORM_KINDS} のどれか: {spec.norm_kind!r}")
        if spec.init not in INITS:
            raise ValueError(f"init は {INITS} のどれか: {spec.init!r}")
        if spec.recurrent is not None and not self.supports_recurrent:
            raise ValueError("Recurrent Depth の backbone は build_vit（RecurrentViT）で作る")
        if not 0 <= spec.drop_path < 1:
            raise ValueError(f"drop_path は 0 以上 1 未満: {spec.drop_path!r}")
        check_pos(spec)
        self.spec = spec
        d = spec.width
        self.patch_embed = nn.Conv2d(3, d, spec.patch, spec.patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d)) if spec.cls_token else None
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d)) if spec.mask_token else None
        self.register_tokens = nn.Parameter(torch.zeros(1, spec.registers, d)) if spec.registers else None
        self._pe0 = 1 if spec.cls_token else 0  # 位置埋め込みのうち CLS の分の数
        self.pos_enc = make_pos(spec)
        if self.pos_enc.additive:  # 表は backbone が持つ（保存する重みのキーは pos_embed）
            self.pos_embed = nn.Parameter(torch.zeros(1, self._pe0 + spec.grid ** 2, d))
        else:  # 位置埋め込みを持たない．周波数は位置の部品が持つ（学習せず，保存もしない）
            self.register_parameter("pos_embed", None)
        hidden = int(d * spec.mlp_ratio)
        moe = set(spec.moe_blocks)
        if any(i < 0 or i >= spec.depth for i in moe):
            raise ValueError(f"moe_blocks がブロックの番号の範囲外: {sorted(moe)}")
        self.blocks = nn.ModuleList(
            [Block(d, spec.heads, partial(make_ffn, spec, i in moe, d, hidden), spec.layerscale, spec.norm,
                   norm_kind=spec.norm_kind, bias=spec.bias, use_layerscale=spec.use_layerscale, drop_path=spec.drop_path)
             for i in range(spec.depth)])
        self._build_extra()
        self.norm = make_norm(d, spec.norm_kind, affine=spec.final_norm_affine)
        # ここに挙げたブロックは，勾配を計算する順伝播で途中の値を残さず，逆伝播のときに計算し直す（activation checkpointing）
        self.checkpoint_blocks: set[int] = set()
        # readout が "pred" のときに使う束ね方（CAPI の predictor）．評価のときに外から付ける
        self.pooler: nn.Module | None = None
        self._init_weights()

    def _build_extra(self) -> None:
        """ブロックと最後の正規化の間に作る部品（派生のクラスが足す．作る順が初期化の乱数の順を決める）．"""

    # ------------------------------------------------------------------ 初期化

    def _init_weights(self) -> None:
        if self.spec.init == "xavier":
            self._init_xavier()
            return
        trunc_normal_init(self)
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if self.cls_token is not None:
            nn.init.normal_(self.cls_token, std=1e-6)
        if self.register_tokens is not None:
            nn.init.normal_(self.register_tokens, std=1e-6)

    def _init_xavier(self) -> None:
        """CAPI の公開コードの初期化（位置埋め込みは CAPI にないので既定と同じ）．"""
        xavier_init(self)
        w = self.patch_embed.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        xavier_init_extra(self)  # MoE のエキスパートを 1 個ごとに（ブロックの順）
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if self.register_tokens is not None:
            nn.init.normal_(self.register_tokens, std=0.02)
        if self.cls_token is not None:
            nn.init.normal_(self.cls_token, std=1e-6)

    # ------------------------------------------------------------------ 位置

    @property
    def rope(self) -> Rope2D | None:
        """回す型の位置の部品（``pos`` が rope2d のとき．CAPI 型の predictor に渡す）．足す型なら None．"""
        return None if self.pos_enc.additive else self.pos_enc

    @property
    def rope_freqs(self) -> Tensor:
        """RoPE の角周波数（rope2d だけ）．"""
        if self.rope is None:
            raise AttributeError("pos が learned の backbone は RoPE の周波数を持たない")
        return self.rope.freqs

    def _pos_patches(self, h: int, w: int) -> Tensor:
        return self.pos_enc.patch_table(self.pos_embed, h, w)

    def patch_pos_embed(self, x: Tensor) -> Tensor:
        """画像 x (B, 3, H, W) の forward でパッチに足す位置埋め込み (1, h·w, D)（格子が学習のときと違えば双三次補間したもの．
        学習の格子なら ``pos_embed`` のパッチの部分そのもので，勾配が流れる）．CAPI 型の predictor の足す型の位置（``pred_pos: encoder``．
        ``pathssl.ssl.cross_pos``）が使う．rope2d の backbone は位置埋め込みを持たないので止める．"""
        if not self.pos_enc.additive:
            raise ValueError("pos が rope2d の backbone は位置埋め込みを持たない（patch_pos_embed は使えない）")
        p = self.spec.patch
        return self._pos_patches(x.shape[-2] // p, x.shape[-1] // p)

    def rope_coords(self, h: int, w: int, keep: Tensor | None, device) -> Tensor:
        """h × w の格子の入力のトークン列 [CLS, register, パッチ]（CLS は持つときだけ）の座標 (B か 1, P + N, 2)（rope2d だけ）．
        keep (B, K) なら残したパッチの座標で，register はその範囲に写す（``rope_scale_reg_to_visible``）．CLS の center も
        その範囲の中心．"""
        return self.rope.token_coords(h, w, self.spec.registers, keep, device)

    # ------------------------------------------------------------------ 入力

    def tokens(self, x: Tensor, mask: Tensor | None = None, keep: Tensor | None = None,
               embed_out: list | None = None) -> Tensor:
        """画像 (B, 3, H, W) からトークン列 (B, P + N, D) を作る（P は ``spec.n_prefix``）．``mask`` は (B, N) の真偽（真が隠す）．

        ``keep`` は (B, K) の残すパッチの番号（0..N-1）で，位置埋め込みを足した後にそのパッチだけを残す（N が K になる）．
        ``embed_out`` にリストを渡すと，パッチの埋め込みの出力（位置埋め込みを足す前，全パッチ (B, N, D)）を足す．
        """
        b = x.shape[0]
        x = self.patch_embed(x)
        h, w = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        if embed_out is not None:
            embed_out.append(x)
        if mask is not None:
            if self.mask_token is None:
                raise ValueError("隠し用のトークンを持たない（capi の）backbone では mask は使えない")
            x = torch.where(mask.unsqueeze(-1), self.mask_token.to(x.dtype), x)
        if self.pos_enc.additive:
            x = x + self._pos_patches(h, w)
        if keep is not None:
            if keep.dim() != 2 or keep.shape[0] != b:
                raise ValueError(f"keep は (B, K) の番号: {tuple(keep.shape)}")
            x = x.gather(1, keep.long().unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        parts = []
        if self.cls_token is not None:
            cls = self.cls_token + self.pos_embed[:, :1] if self.pos_enc.additive else self.cls_token
            parts.append(cls.expand(b, -1, -1))
        if self.register_tokens is not None:
            parts.append(self.register_tokens.expand(b, -1, -1))
        parts.append(x)
        return torch.cat(parts, dim=1)

    # ------------------------------------------------------------------ ブロック

    def _checkpoint_order(self) -> list[int]:
        """再計算するブロックを選ぶ順．"""
        return list(range(self.spec.depth))

    def set_checkpointing(self, n: int | bool) -> None:
        """再計算するブロックを n 個選ぶ（True なら全部）．"""
        order = self._checkpoint_order()
        k = len(order) if n is True else int(n)
        self.checkpoint_blocks = set(order[:k])

    def _blk(self, i: int, x: Tensor, rope: RopeTables | None = None) -> Tensor:
        blk = self.blocks[i]
        if i in self.checkpoint_blocks and torch.is_grad_enabled():
            # 再計算は逆伝播のスレッドで行われ，torch.compile の前提（スレッド数など）が変わってコンパイルし直しになるので，
            # 再計算するブロックはコンパイルせずに（forward を直接）動かす
            if rope is None:
                return checkpoint(blk.forward, x, use_reentrant=False)
            return checkpoint(blk.forward, x, rope, use_reentrant=False)
        return blk(x) if rope is None else blk(x, rope)

    def _taps(self, layers: Sequence[int] | None) -> tuple[list[int] | None, dict[int, Tensor] | None]:
        """``layers`` の番号の列と，その番号のブロックの直後のトークン列を入れる辞書．"""
        if layers is None:
            return None, None
        layers = [int(i) for i in layers]
        bad = [i for i in layers if not 0 <= i < self.spec.depth]
        if bad:
            raise ValueError(f"layers がブロックの番号の範囲外: {bad}")
        return layers, dict.fromkeys(layers)

    def _run(self, x: Tensor, iters: int | Tensor | None, taps: dict[int, Tensor] | None = None,
             rope: RopeTables | None = None) -> Tensor:
        """ブロックを順に通す．``taps`` の鍵に挙げた番号のブロックの直後のトークン列を，その値に入れる．
        iters は繰り返しを持つ backbone（RecurrentViT）だけが使う．"""
        for i in range(len(self.blocks)):
            x = self._blk(i, x, rope)
            if taps is not None and i in taps:
                taps[i] = x
        return x

    def forward(self, x: Tensor, mask: Tensor | None = None, iters: int | Tensor | None = None,
                keep: Tensor | None = None, layers: Sequence[int] | None = None,
                embed: bool = False) -> dict[str, Tensor | list[Tensor]]:
        """出力は最後の正規化の後の ``cls`` (B, D)，``cls_token`` (B, D)，``patch`` (B, N, D)，``reg`` (B, R, D)，
        ``prefix`` (B, P, D)（パッチの前のトークン．CLS と register）．

        - ``cls`` は ``readout`` に従い，``cls_token`` は CLS のトークン（CLS を持たない backbone は出さない）．
        - ``mask``: (B, N) の真偽（真が隠す）．隠すパッチの埋め込みを隠し用のトークンに置き換える．
        - ``iters``: Recurrent Depth の反復回数（RecurrentViT だけ．整数か画像ごとの整数の列）．
        - ``keep``: (B, K) の long．残すパッチの番号（0..N-1）．CLS と register は常に残し，``patch`` は (B, K, D) になる．
          画像ごとの K は同じにそろえて与える．``mask`` とは同時に使えない．
        - ``layers``: ブロックの番号（0 から数える）の列．その番号のブロックの直後のトークン列（正規化する前の，CLS・register・
          パッチの全部．(B, P + N, D)）を，同じ順のリストにして ``layers`` で返す．
        - ``embed``: 真なら，パッチの埋め込みの出力（位置埋め込みを足す前，全パッチ (B, N, D)）を ``embed`` で返す．
        """
        if mask is not None and keep is not None:
            raise ValueError("mask と keep は同時に与えられない")
        if self.spec.readout == "pred" and (self.pooler is None or keep is not None or mask is not None):
            raise ValueError("readout が pred のときは pooler を付け，隠さない画像を入れる")
        layers, taps = self._taps(layers)
        emb: list | None = [] if embed else None
        t = self.tokens(x, mask, keep, embed_out=emb)
        coords = rope = None
        if self.rope is not None:
            ps = self.spec.patch
            coords = self.rope_coords(x.shape[-2] // ps, x.shape[-1] // ps, keep, t.device)
            rope = self.rope.tables(coords)
        with forward_scope([b.ffn for b in self.blocks], t, mask, self.spec.n_prefix):
            y = self._run(t, iters, taps, rope)
        y = self.norm(y)
        r, p = self.spec.registers, self.spec.n_prefix
        patch = y[:, p:]
        if self.spec.readout == "cls":
            read = y[:, 0]
        elif self.spec.readout == "mean":
            read = patch.mean(1)
        else:
            ppos = self.pooler.pos
            if ppos.additive != self.pos_enc.additive:
                raise ValueError(f"backbone の pos（{self.spec.pos}）と pooler の位置の入れ方が組になっていない"
                                 "（rope2d は両方で使う）")
            read = self.pooler.pool(y[:, :p], patch, **ppos.pool_kwargs(self, x, coords, patch.device)).to(patch.dtype)
        out = {"cls": read, "reg": y[:, p - r:p], "patch": patch, "prefix": y[:, :p]}
        if self.cls_token is not None:
            out["cls_token"] = y[:, 0]
        if taps is not None:
            out["layers"] = [taps[i] for i in layers]
        if emb is not None:
            out["embed"] = emb[0]
        if coords is not None:
            out["coords"] = coords
        return out

    # ------------------------------------------------------------------ 補助

    def moe_layers(self) -> list[tuple[int, MoEFFN]]:
        return moe_layers(self.blocks)

    def set_route_recording(self, on: bool, keep_topi: bool = False) -> None:
        """MoE の層の振り分けの記録を始める（on．keep_topi なら選んだ番号も残す）か止める（記録を捨てる）．"""
        set_route_recording(self.blocks, on, keep_topi)

    def route_records(self) -> list:
        """MoE の層の振り分けの記録（ブロックの番号，記録の列）．"""
        return route_records(self.blocks)
