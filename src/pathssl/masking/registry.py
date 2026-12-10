"""隠し方の登録の表: 名前 → 1 バッチぶんの隠し方の生成器．

生成器は ``make(rng, batch_size, grid, **args)`` で 1 バッチぶんの番号の辞書（返すキーは登録の ``keys``）を返す．
受け取る引数の名前は登録の ``args``（与えなければ生成器の既定値）．表の値はモジュールの関数なので，データの読み出しの
ワーカーには名前と引数（文字列と辞書）だけを渡せばよい（pickle できる）．

手法は要るバッチのキーを宣言し，学習を作るときに ``check_masks`` で組を確かめる（知らない名前，受け取らない引数，
足りないキーは止める）．

外のモジュールから ``register_mask`` で足すときは，データの読み出しのワーカーの起動の方法に注意する: fork のワーカーは
親の表を写すが，spawn（と forkserver）のワーカーは pathssl を読み直すので，登録はワーカーが import するモジュール
（手法のモジュールなど）の読み込みの中で起きる必要がある（学習の台本の中だけで登録すると，ワーカーの表にない）．
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import torch

from pathssl.masking.blocks import (beit_masks, checkerboard_masks, ibot_masks, inverse_block_masks, inverse_block_masks_capi,
                                   multiblock_masks, random_square_masks)

MaskFn = Callable[..., dict[str, torch.Tensor]]


@dataclass(frozen=True)
class MaskKind:
    name: str
    make: MaskFn  # (rng, batch_size, grid, **args) -> {キー: Tensor}
    keys: tuple[str, ...]  # 返すバッチのキー
    args: tuple[str, ...]  # 受け取る引数の名前
    check: Callable[[dict], None] | None = None  # 引数の値の確かめ（誤りは ValueError．設定の確かめと check_masks で起動の前に呼ぶ）


MASKS: dict[str, MaskKind] = {}
# 生成器の引数の型（設定の値をこの型にして渡す．列は tuple）
ARG_TYPES: dict[str, type] = {"prob": float, "ratio": tuple, "n_targets": int, "target_scale": tuple, "target_aspect": tuple,
                              "context_scale": tuple, "min_context": float, "max_tries": int, "mask_ratio": float,
                              "aspect": tuple, "roll": bool, "block_size": int}


def mask_args(name: str, cfg: dict) -> dict:
    """設定の ``mask`` の節（``kind`` と生成器の引数）から，生成器に渡す引数（``ARG_TYPES`` の型にしたもの．null の値は
    渡さず，生成器の既定値を使う）．"""
    mk = mask_kind(name)
    extra = sorted(set(cfg) - {"kind"} - set(mk.args))
    if extra:
        raise ValueError(f"隠し方 {name!r} は引数 {extra} を受け取らない（受け取るのは {list(mk.args)}）")
    return {k: ARG_TYPES[k](v) for k, v in cfg.items() if k != "kind" and v is not None}


def register_mask(name: str, keys: Iterable[str], args: Iterable[str] = (), check: Callable[[dict], None] | None = None):
    """生成器を名前で登録する（同じ名前は止める）．``check`` は引数の値の確かめ（受け取る引数の辞書．誤りは ValueError）．"""
    def deco(fn: MaskFn) -> MaskFn:
        if name in MASKS:
            raise ValueError(f"隠し方 {name!r} はもう登録してある")
        MASKS[name] = MaskKind(name, fn, tuple(keys), tuple(args), check)
        return fn
    return deco


def mask_kind(name: str) -> MaskKind:
    if name not in MASKS:
        raise ValueError(f"隠し方の種類が不明: {name!r}")
    return MASKS[name]


def check_masks(name: str, args: dict, needs: Iterable[str]) -> MaskKind:
    """隠し方の名前と引数が登録の表に合い，返すキーが手法の要るキー ``needs`` を含むことを確かめる．"""
    mk = mask_kind(name)
    extra = sorted(set(args) - set(mk.args))
    if extra:
        raise ValueError(f"隠し方 {name!r} は引数 {extra} を受け取らない（受け取るのは {list(mk.args)}）")
    if mk.check is not None:
        mk.check(args)
    missing = sorted(set(needs) - set(mk.keys))
    if missing:
        raise ValueError(f"隠し方 {name!r} はバッチのキー {missing} を返さない（返すのは {list(mk.keys)}．手法が要るキー "
                         f"{sorted(set(needs))}）")
    return mk


def make_masks(kind: str, args: dict, rng: np.random.Generator, batch_size: int, grid: int) -> dict[str, torch.Tensor]:
    """1 バッチぶんの隠し方（登録の表で ``kind`` の生成器を引く）．"""
    mk = mask_kind(kind)
    extra = set(args) - set(mk.args)
    if extra:
        raise ValueError(f"隠し方 {kind!r} は引数 {sorted(extra)} を受け取らない（受け取るのは {list(mk.args)}）")
    return mk.make(rng, batch_size, grid, **args)


@register_mask("ibot", keys=("masks",), args=("prob", "ratio"))
def _ibot(rng: np.random.Generator, batch_size: int, grid: int, **args) -> dict[str, torch.Tensor]:
    """iBOT: ``masks`` (B, 2, N) 真偽（大きいクロップ 2 枚ぶん．真が隠す）．"""
    return {"masks": torch.from_numpy(ibot_masks(rng, 2 * batch_size, grid=grid, **args)).view(batch_size, 2, -1)}


@register_mask("multiblock", keys=("ctx", "tgt"),
               args=("n_targets", "target_scale", "target_aspect", "context_scale", "min_context", "max_tries"))
def _multiblock(rng: np.random.Generator, batch_size: int, grid: int, **args) -> dict[str, torch.Tensor]:
    """I-JEPA の multi-block: ``ctx`` (B, Nc) と ``tgt`` (B, T, Nt) のパッチの番号．"""
    ctx, tgt = multiblock_masks(rng, batch_size, grid=grid, **args)
    return {"ctx": torch.from_numpy(ctx), "tgt": torch.from_numpy(tgt)}


@register_mask("inverse", keys=("vis", "hid"), args=("mask_ratio", "aspect"))
def _inverse(rng: np.random.Generator, batch_size: int, grid: int, **args) -> dict[str, torch.Tensor]:
    """CAPI の逆ブロック＋roll: ``vis`` (B, Nv)（昇順）と ``hid`` (B, Nm)（無作為な順）のパッチの番号．"""
    vis, hid = inverse_block_masks(rng, batch_size, grid=grid, **args)
    return {"vis": torch.from_numpy(vis), "hid": torch.from_numpy(hid)}


@register_mask("inverse_capi", keys=("vis", "hid"), args=("mask_ratio", "aspect", "roll"))
def _inverse_capi(rng: np.random.Generator, batch_size: int, grid: int, **args) -> dict[str, torch.Tensor]:
    """CAPI の公開コードの逆ブロック（形 h = ceil√(Nv·a)，w = ceil√(Nv / a) をラスタ順で切る，見せる数 N − int(rN)）．
    返すキーは ``inverse`` と同じ．"""
    vis, hid = inverse_block_masks_capi(rng, batch_size, grid=grid, **args)
    return {"vis": torch.from_numpy(vis), "hid": torch.from_numpy(hid)}


@register_mask("random_squares", keys=("vis", "hid"), args=("mask_ratio", "block_size", "roll"))
def _random_squares(rng: np.random.Generator, batch_size: int, grid: int, **args) -> dict[str, torch.Tensor]:
    """SimMIM の無作為の隠し方を block_size × block_size の塊で行い，roll をかける（隠す数は round(N × mask_ratio)．
    ``pathssl.masking.blocks.random_square_masks``）．返すキーは ``inverse`` と同じ．"""
    vis, hid = random_square_masks(rng, batch_size, grid=grid, **args)
    return {"vis": torch.from_numpy(vis), "hid": torch.from_numpy(hid)}


@register_mask("ibot_squares", keys=("masks",), args=("prob", "mask_ratio", "block_size", "roll"))
def _ibot_squares(rng: np.random.Generator, batch_size: int, grid: int, prob: float = 1.0, **args) -> dict[str, torch.Tensor]:
    """iBOT と CAPI の間の隠し方: DINO と iBOT の大きいクロップ 2 枚それぞれを確率 ``prob`` で隠し（iBOT と同じ．隠さない
    クロップは全部見せる），隠すクロップには ``random_squares`` と同じ隠し方（塊を無作為に置き roll，隠す数
    round(N × mask_ratio)）をかける．返すキーは ``ibot`` と同じ ``masks`` (B, 2, N) 真偽．"""
    _, hid = random_square_masks(rng, 2 * batch_size, grid=grid, **args)
    m = np.zeros((2 * batch_size, grid * grid), dtype=bool)
    np.put_along_axis(m, hid, True, axis=1)
    m[rng.random(2 * batch_size) >= prob] = False
    return {"masks": torch.from_numpy(m).view(batch_size, 2, -1)}


def _checkerboard_check(args: dict) -> None:
    if args.get("roll"):
        raise ValueError("市松は roll をかけない（設定の mask に roll: false を書く）")


@register_mask("checkerboard", keys=("vis", "hid"), args=("mask_ratio", "roll"), check=_checkerboard_check)
def _checkerboard(rng: np.random.Generator, batch_size: int, grid: int, **args) -> dict[str, torch.Tensor]:
    """市松（行と列の番号の和の偶奇の組を確率 1/2 で選び，その組から先に隠す．roll なし．``roll`` は false だけを受け取る
    （base.yaml の ``roll: true`` を設定で false に打ち消すため）．``pathssl.masking.blocks.checkerboard_masks``）．返すキーは
    ``inverse`` と同じ．"""
    vis, hid = checkerboard_masks(rng, batch_size, grid=grid, **args)
    return {"vis": torch.from_numpy(vis), "hid": torch.from_numpy(hid)}


@register_mask("beit", keys=("vis", "hid"), args=("mask_ratio", "roll"))
def _beit(rng: np.random.Generator, batch_size: int, grid: int, **args) -> dict[str, torch.Tensor]:
    """BEiT 型の長方形（16 パッチ以上を基本に，残りが 16 を下回ると端数を小さい長方形で埋める．縦横比 0.3〜1/0.3）で
    ちょうど round(N × mask_ratio) 枚を隠し，roll をかける
    （``pathssl.masking.blocks.beit_masks``）．返すキーは ``inverse`` と同じ．"""
    vis, hid = beit_masks(rng, batch_size, grid=grid, **args)
    return {"vis": torch.from_numpy(vis), "hid": torch.from_numpy(hid)}
