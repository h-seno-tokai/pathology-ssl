"""CAPI（Darcet ら，arXiv:2502.08769）の公開コードの 2 次元の RoPE（``model.pos: rope2d``．既定の位置の部品）．

出典: CAPI の公開コード（https://github.com/facebookresearch/capi，Copyright (c) Meta Platforms, Inc. and affiliates，
Apache License 2.0）の model.py の Rope に合わせた．

公開コード（github.com/facebookresearch/capi の ``model.py``）の仕様を読んで書いたもの（コードは写していない）．座標，register の
座標，周波数，どのトークンを回すかは公開コードと同じで，角度の並べ方と計算の精度だけを直してある（下の 2 点）．

- パッチの座標（``coords``）: ``unit``（公開コードと同じ）は格子の行と列の各軸を ``linspace(0, 1, 格子の数)`` で [0, 1] に
  正規化した（行，列）．入力の大きさを変えても画像の端は 0 と 1 になる．``pixel`` はパッチの中心の画素の位置を基準の大きさ
  ``ref_size`` で割った（行，列）= ((i + 0.5) · patch / ref_size，(j + 0.5) · patch / ref_size)．入力の大きさでは割らないので，
  パッチの大きさや入力の大きさを変えても，入力の画像の上の同じ画素の距離は同じ座標の差になる．番号 = 行 × 幅 + 列．
- register の座標: ``edge`` は 4 の倍数の個数を単位正方形の 4 辺に同じ数ずつ置く（辺ごとに c = 0, 1/s, ..., (s − 1)/s．
  s は個数 / 4）．順に（c, 0），（1, c），（1 − c, 1），（0, 1 − c）．``zeros`` はすべて（0, 0）．
  ``scale_reg_to_visible`` なら，画像ごとに見せたパッチの座標の各軸の最小 mi と最大 ma で ``mi + 座標 × (ma − mi)`` に写す．
  register も回す（注意の query と key のどちらでも）．
- CLS の座標（``cls_coords``．CLS を持つ backbone だけ．公開コードの backbone は CLS を持たない）: ``center`` は画像ごとの
  パッチの座標の各軸の最小と最大の中点，``origin`` は原点（角度 0 で，回さないのと同じ）．CLS は列の先頭に置く．
- 周波数: ヘッドの次元 D の D/4 個．``max_freq · (max_freq / min_freq) ** linspace(0, −1, D/4)``（max_freq から min_freq の
  等比）に 2π を掛けた角周波数．学習しない（buffer）．
- 回し方: ``x·cos a + rotate_half(x)·sin a``．``rotate_half`` はヘッドの次元の全体を半分に分けて（−後半，前半）にする
  （チャネル j と j + D/2 が組．公開コードと同じ）．
- 角度の列 a（D 個．公開コードから直した所）: a[0:D/4] = 行 × f，a[D/4:D/2] = 列 × f，a[D/2:3D/4] = 行 × f，
  a[3D/4:D] = 列 × f．組 (j, j + D/2) の 2 つのチャネルが同じ角度になるので 2 次元の回転になり，長さを保ち，パッチどうしの
  注意の重みは座標の差だけで決まる．公開コードは a[0:D/2] = 行 × [f, f]，a[D/2:D] = 列 × [f, f] で，組の 2 つのチャネルの
  角度（行と列）が違うので回転になっていない．行と列の座標が等しいトークンでは，どちらの並べ方でも同じ値になる．
- 精度（公開コードから直した所）: 公開コードは全体を bfloat16 で動かすので座標と角度も bfloat16 で丸まる（角度は最大で
  2π × 7 ≈ 44）．ここでは座標・角度・回転を float32 で計算し，回した結果を元の型に戻す．
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

REGISTER_COORDS = ("edge", "zeros")
PATCH_COORDS = ("unit", "pixel")  # パッチの座標の取り方（設定の model.rope_coords）
CLS_COORDS = ("center", "origin")  # CLS の座標の取り方（設定の model.rope_cls_coords．CLS を持つ backbone だけ）
RopeTables = tuple[Tensor, Tensor]  # (cos, sin)．各 (B か 1, 1, トークンの数, ヘッドの次元)（float32）


def rope_freqs(head_dim: int, max_freq: float, min_freq: float, device=None) -> Tensor:
    """1 つの座標の軸の角周波数 (head_dim / 4,)（float32）．"""
    if head_dim % 4:
        raise ValueError(f"RoPE の注意のヘッドの次元は 4 の倍数: {head_dim}")
    ratio = float(max_freq) / float(min_freq)
    f = float(max_freq) * ratio ** torch.linspace(0, -1, head_dim // 4, device=device)
    return f * 2 * math.pi


def grid_coords(h: int, w: int, device=None) -> Tensor:
    """h × w の格子のパッチの（行，列）の座標 (h·w, 2)（float32．各軸を [0, 1] に正規化．番号 = 行 × w + 列 の順）．"""
    rows = torch.linspace(0, 1, h, device=device)
    cols = torch.linspace(0, 1, w, device=device)
    r, c = torch.meshgrid(rows, cols, indexing="ij")
    return torch.stack([r.reshape(-1), c.reshape(-1)], dim=-1)


def pixel_grid_coords(h: int, w: int, patch: int, ref_size: float, device=None) -> Tensor:
    """h × w の格子のパッチの中心の画素の位置 ÷ ref_size の（行，列）の座標 (h·w, 2)（float32．番号 = 行 × w + 列 の順）．
    行 i の座標は (i + 0.5) · patch / ref_size（列も同じ）．"""
    rows = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * patch / ref_size
    cols = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * patch / ref_size
    r, c = torch.meshgrid(rows, cols, indexing="ij")
    return torch.stack([r.reshape(-1), c.reshape(-1)], dim=-1)


def base_register_coords(n: int, kind: str, device=None) -> Tensor:
    """register の写す前の座標 (n, 2)（float32）．``edge`` は単位正方形の 4 辺，``zeros`` は原点．"""
    if kind == "zeros":
        return torch.zeros(n, 2, device=device)
    if kind != "edge":
        raise ValueError(f"register の座標は {REGISTER_COORDS} のどれか: {kind!r}")
    if n % 4:
        raise ValueError(f"edge の register の数は 4 の倍数: {n}")
    s = n // 4
    c = torch.arange(s, device=device, dtype=torch.float32) / s
    zero, one = torch.zeros(s, device=device), torch.ones(s, device=device)
    rows = torch.cat([c, one, 1 - c, zero])
    cols = torch.cat([zero, c, one, 1 - c])
    return torch.stack([rows, cols], dim=-1)


def token_coords(patch: Tensor, n_reg: int, kind: str, scale_to_visible: bool, cls: str | None = None) -> Tensor:
    """トークン列 [register × n_reg, パッチ] の座標 (B, n_reg + K, 2)．patch (B, K, 2) は並べたパッチの座標．
    ``scale_to_visible`` なら register の座標を画像ごとにパッチの座標の各軸の最小・最大の範囲に写す．
    ``cls`` を与えると列の先頭に CLS の座標を足す (B, 1 + n_reg + K, 2)（``center``: 画像ごとのパッチの座標の各軸の最小と
    最大の中点，``origin``: 原点）．"""
    b = patch.shape[0]
    reg = base_register_coords(n_reg, kind, device=patch.device).unsqueeze(0)
    if scale_to_visible and n_reg:
        lo = patch.amin(dim=1, keepdim=True)
        hi = patch.amax(dim=1, keepdim=True)
        reg = lo + reg * (hi - lo)
    else:
        reg = reg.expand(b, -1, -1)
    if cls is None:
        return torch.cat([reg, patch], dim=1)
    if cls == "center":
        c = (patch.amin(dim=1, keepdim=True) + patch.amax(dim=1, keepdim=True)) / 2
    elif cls == "origin":
        c = patch.new_zeros(b, 1, 2)
    else:
        raise ValueError(f"CLS の座標は {CLS_COORDS} のどれか: {cls!r}")
    return torch.cat([c, reg, patch], dim=1)


def rope_tables(coords: Tensor, freqs: Tensor) -> RopeTables:
    """座標 (B, N, 2) と角周波数 (D/4,) から cos と sin (B, 1, N, D)（float32）．角度の列は [行 f, 列 f, 行 f, 列 f]
    （組 (j, j + D/2) が同じ角度）．"""
    c = coords.float()
    f = freqs.float()
    row = c[..., 0:1] * f
    col = c[..., 1:2] * f
    ang = torch.cat([row, col, row, col], dim=-1)
    return ang.cos().unsqueeze(1), ang.sin().unsqueeze(1)


def rotate_half(x: Tensor) -> Tensor:
    """最後の次元の全体を半分に分けて（−後半，前半）にする（チャネル j と j + D/2 が組）．"""
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


def apply_rope(x: Tensor, tables: RopeTables) -> Tensor:
    """x (B, H, N, D) を回す（float32 で計算して x の型に戻す）．"""
    cos, sin = tables
    xf = x.float()
    return (xf * cos + rotate_half(xf) * sin).to(x.dtype)


def select_rows(tables: RopeTables | None, rows: Tensor | None) -> RopeTables | None:
    """stochastic depth で選んだ画像 rows の表（表が画像ごとでなければそのまま）．"""
    if tables is None or rows is None or tables[0].shape[0] == 1:
        return tables
    return tables[0].index_select(0, rows), tables[1].index_select(0, rows)


class Rope2D(nn.Module):
    """回す型の位置の部品（2 次元の RoPE）．backbone が作り，CAPI 型の predictor にそのまま渡して共有する．

    角周波数（``freqs``．学習せず，保存もしない．設定から作り直す），パッチの座標の取り方（``coords``．``unit`` か ``pixel``．
    ``pixel`` はパッチの画素数 ``patch`` と基準の大きさ ``ref_size`` を使う），register の座標の決め方，CLS の座標の取り方
    （``cls_coords``．CLS を持つ backbone だけ．None なら CLS の座標を作らない）を持つ．
    パッチの座標はすべて ``patch_coords`` で作る: backbone の自己注意は ``token_coords`` の座標で全トークン（CLS，register，
    パッチ）の query と key を回し，predictor の cross-attention は予測する位置の座標（``patch_coords`` の行）で query を，
    記憶の座標で key を回す（どちらも ``tables`` の表）．
    """

    kind = "rope2d"
    additive = False  # 埋め込みを足さず，query と key を回す

    def __init__(self, head_dim: int, max_freq: float, min_freq: float, register_coords: str,
                 scale_reg_to_visible: bool, coords: str = "unit", patch: int | None = None,
                 ref_size: float | None = None, cls_coords: str | None = None):
        super().__init__()
        if cls_coords is not None and cls_coords not in CLS_COORDS:
            raise ValueError(f"RoPE の CLS の座標は {CLS_COORDS} のどれか: {cls_coords!r}")
        if coords not in PATCH_COORDS:
            raise ValueError(f"RoPE のパッチの座標は {PATCH_COORDS} のどれか: {coords!r}")
        if coords == "pixel" and (patch is None or ref_size is None):
            raise ValueError("pixel の座標はパッチの画素数と基準の大きさを使う")
        if coords == "unit" and ref_size is not None:
            raise ValueError(f"unit の座標は基準の大きさを使わない: {ref_size!r}")
        self.head_dim = int(head_dim)
        self.max_freq, self.min_freq = float(max_freq), float(min_freq)
        self.coords = coords
        self.patch = int(patch) if coords == "pixel" else None  # unit では使わない
        self.ref_size = None if ref_size is None else float(ref_size)
        self.register_coords = register_coords
        self.scale_reg_to_visible = scale_reg_to_visible
        self.cls_coords = cls_coords
        self.register_buffer("freqs", rope_freqs(head_dim, max_freq, min_freq), persistent=False)

    def patch_coords(self, h: int, w: int, device=None) -> Tensor:
        """h × w の格子のパッチの（行，列）の座標 (h·w, 2)（float32．番号 = 行 × w + 列 の順．``coords`` の取り方）．"""
        if self.coords == "pixel":
            return pixel_grid_coords(h, w, self.patch, self.ref_size, device=device)
        return grid_coords(h, w, device=device)

    def setting(self) -> tuple:
        """座標の取り方と周波数の設定（backbone と predictor の部品が同じ枠で回すことを確かめるのに使う）．"""
        return (self.head_dim, self.max_freq, self.min_freq, self.coords, self.patch, self.ref_size, self.register_coords,
                self.scale_reg_to_visible, self.cls_coords)

    def token_coords(self, h: int, w: int, n_reg: int, keep: Tensor | None, device) -> Tensor:
        """h × w の格子の入力のトークン列 [CLS（``cls_coords`` があるとき）, register × n_reg, パッチ] の座標
        (B か 1, (1 +) n_reg + N, 2)．keep (B, K) なら残したパッチの座標で，register と CLS の center はその範囲から決める．"""
        g = self.patch_coords(h, w, device=device)
        patch = g.unsqueeze(0) if keep is None else g[keep.to(device).long()]
        return token_coords(patch, n_reg, self.register_coords, self.scale_reg_to_visible, self.cls_coords)

    def tables(self, coords: Tensor) -> RopeTables:
        """座標 (B, N, 2) の cos と sin の表（``rope_tables``）．"""
        return rope_tables(coords, self.freqs)
