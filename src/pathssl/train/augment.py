"""GPU でまとめて行うクロップと拡張．入力は 392×392 の uint8 のタイル (B, 3, H, W)．

- クロップ（Virchow2 の ECT）: タイルの中の一様な位置から，面積が出力の 0.9〜1.1 倍，縦横比が 0.95〜1.05 の範囲を切り出し，
  双三次補間で出力の大きさにする．大きいクロップ（224）を 2 枚，小さいクロップ（96）を 8 枚，互いに独立に切り出す．
  左右の反転（確率 0.5）と 0・90・180・270 度の回転も，切り出しと同じ座標変換で行う．
- 色の拡張（BYOL の値）: 明るさ 0.4，コントラスト 0.4，彩度 0.2，色相 0.1 の揺らぎを確率 0.8 で（4 つの順番はクロップごとに
  ランダム），グレースケール化を確率 0.2，ガウスぼかし（標準偏差 0.1〜2.0）を大きいクロップの 1 枚目は確率 1.0，2 枚目は 0.1，
  小さいクロップは 0.5，ソラリゼーションを大きいクロップの 2 枚目だけに確率 0.2．
- 最後に ImageNet の平均と標準偏差で標準化する．

出力は大きいクロップ (2B, 3, 224, 224) と小さいクロップ (8B, 3, 96, 96) で，どちらもクロップの番号が先（v * B + b）の順に並ぶ．
乱数は ``torch.Generator``（GPU）から引く．色相の変換（RGB → HSV → RGB）は要素ごとの演算が多いので，GPU では
``torch.compile`` でまとめる（結果は同じで，約 3 倍速い）．
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
GRAY = (0.299, 0.587, 0.114)


@dataclass(frozen=True)
class AugmentSpec:
    global_size: int = 224
    local_size: int = 96
    n_global: int = 2
    n_local: int = 8
    scale: tuple[float, float] = (0.9, 1.1)
    # 大きいクロップと小さいクロップで切り出す範囲を変えるとき（出力の面積に対する比．None なら scale）．
    # 範囲がタイルを超える分は，タイルの大きさで切る
    global_scale: tuple[float, float] | None = None
    local_scale: tuple[float, float] | None = None
    aspect: tuple[float, float] = (0.95, 1.05)
    jitter_p: float = 0.8
    brightness: float = 0.4
    contrast: float = 0.4
    saturation: float = 0.2
    hue: float = 0.1
    gray_p: float = 0.2
    blur_sigma: tuple[float, float] = (0.1, 2.0)
    blur_p: tuple[float, float, float] = (1.0, 0.1, 0.5)  # 大きいクロップの 1 枚目，2 枚目，小さいクロップ
    solarize_p: float = 0.2  # 大きいクロップの 2 枚目だけ


def _uniform(n: int, lo: float, hi: float, g: torch.Generator, device) -> Tensor:
    return torch.rand(n, generator=g, device=device) * (hi - lo) + lo


def _gray(x: Tensor) -> Tensor:
    w = x.new_tensor(GRAY).view(1, 3, 1, 1)
    return (x * w).sum(1, keepdim=True)


def crop_views(x: Tensor, size: int, spec: AugmentSpec, g: torch.Generator,
               scale: tuple[float, float] | None = None) -> Tensor:
    """x (B, 3, H, W) float の各画像から 1 枚ずつ，ECT・反転・回転をかけたクロップ (B, 3, size, size) を作る．"""
    b, _, h, w = x.shape
    dev = x.device
    area = _uniform(b, *(scale or spec.scale), g, dev)
    log_a = _uniform(b, math.log(spec.aspect[0]), math.log(spec.aspect[1]), g, dev)
    a = log_a.exp()
    cw = (size * torch.sqrt(area * a)).clamp(max=w)
    ch = (size * torch.sqrt(area / a)).clamp(max=h)
    cx = cw / 2 + torch.rand(b, generator=g, device=dev) * (w - cw)
    cy = ch / 2 + torch.rand(b, generator=g, device=dev) * (h - ch)
    flip = torch.where(torch.rand(b, generator=g, device=dev) < 0.5, -1.0, 1.0)
    k = torch.randint(0, 4, (b,), generator=g, device=dev)
    cos = torch.tensor([1.0, 0.0, -1.0, 0.0], device=dev)[k]
    sin = torch.tensor([0.0, 1.0, 0.0, -1.0], device=dev)[k]
    # 出力の座標 (u, v) ∈ [-1, 1]² → 反転 → 回転 → 切り出す範囲へ拡大 → 位置へ移動（入力の座標も [-1, 1]）
    sx, sy = cw / w, ch / h
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0] = sx * cos * flip
    theta[:, 0, 1] = -sx * sin
    theta[:, 1, 0] = sy * sin * flip
    theta[:, 1, 1] = sy * cos
    theta[:, 0, 2] = 2 * cx / w - 1
    theta[:, 1, 2] = 2 * cy / h - 1
    grid = F.affine_grid(theta, [b, 3, size, size], align_corners=False)
    out = F.grid_sample(x, grid, mode="bicubic", padding_mode="border", align_corners=False)
    return out.clamp_(0, 1)


def _rgb_to_hsv(x: Tensor) -> Tensor:
    r, gg, b = x.unbind(1)
    maxc, _ = x.max(1)
    minc, _ = x.min(1)
    v = maxc
    delta = maxc - minc
    s = delta / maxc.clamp_min(1e-8)
    dc = delta.clamp_min(1e-8)
    rc, gc, bc = (maxc - r) / dc, (maxc - gg) / dc, (maxc - b) / dc
    hh = torch.where(maxc == r, bc - gc, torch.where(maxc == gg, 2.0 + rc - bc, 4.0 + gc - rc))
    hh = torch.where(delta > 0, (hh / 6.0) % 1.0, torch.zeros_like(hh))
    return torch.stack([hh, s, v], 1)


def _hsv_to_rgb(x: Tensor) -> Tensor:
    h, s, v = x.unbind(1)
    i = torch.floor(h * 6.0)
    f = h * 6.0 - i
    i = i.long() % 6
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r = torch.stack([v, q, p, p, t, v], 1).gather(1, i.unsqueeze(1)).squeeze(1)
    gg = torch.stack([t, v, v, q, p, p], 1).gather(1, i.unsqueeze(1)).squeeze(1)
    b = torch.stack([p, p, t, v, v, q], 1).gather(1, i.unsqueeze(1)).squeeze(1)
    return torch.stack([r, gg, b], 1)


def _hue_shift(x: Tensor, delta: Tensor) -> Tensor:
    hsv = _rgb_to_hsv(x)
    h = (hsv[:, 0] + delta.view(-1, 1, 1)) % 1.0
    return _hsv_to_rgb(torch.stack([h, hsv[:, 1], hsv[:, 2]], 1)).clamp(0, 1)


_hue_compiled = None


def hue_shift(x: Tensor, delta: Tensor) -> Tensor:
    global _hue_compiled
    if not x.is_cuda:
        return _hue_shift(x, delta)
    if _hue_compiled is None:
        _hue_compiled = torch.compile(_hue_shift, dynamic=True)
    return _hue_compiled(x, delta)


def _blend(a: Tensor, b: Tensor, f: Tensor) -> Tensor:
    return (f.view(-1, 1, 1, 1) * a + (1 - f.view(-1, 1, 1, 1)) * b).clamp_(0, 1)


def color_jitter(x: Tensor, spec: AugmentSpec, g: torch.Generator) -> Tensor:
    """明るさ・コントラスト・彩度・色相の揺らぎを，確率 ``jitter_p`` で，クロップごとにランダムな順番でかける．"""
    n, dev = x.shape[0], x.device
    on = torch.rand(n, generator=g, device=dev) < spec.jitter_p
    fb = _uniform(n, 1 - spec.brightness, 1 + spec.brightness, g, dev)
    fc = _uniform(n, 1 - spec.contrast, 1 + spec.contrast, g, dev)
    fs = _uniform(n, 1 - spec.saturation, 1 + spec.saturation, g, dev)
    fh = _uniform(n, -spec.hue, spec.hue, g, dev)
    order = torch.argsort(torch.rand(n, 4, generator=g, device=dev), dim=1)
    x = x.clone()
    for pos in range(4):
        for op in range(4):
            sel = (on & (order[:, pos] == op)).nonzero().squeeze(1)
            if sel.numel() == 0:
                continue
            xs = x.index_select(0, sel)
            if op == 0:
                xs = (xs * fb[sel].view(-1, 1, 1, 1)).clamp_(0, 1)
            elif op == 1:
                mean = _gray(xs).mean(dim=(1, 2, 3), keepdim=True)
                xs = _blend(xs, mean.expand_as(xs), fc[sel])
            elif op == 2:
                xs = _blend(xs, _gray(xs).expand_as(xs), fs[sel])
            else:
                xs = hue_shift(xs, fh[sel])
            x.index_copy_(0, sel, xs)
    return x


def gaussian_blur(x: Tensor, p: float, spec: AugmentSpec, g: torch.Generator) -> Tensor:
    """確率 p で，標準偏差を一様に引いたガウスぼかしをかける（核は 3σ の最大まで，鏡映で端を埋める）．"""
    n, dev = x.shape[0], x.device
    sel = (torch.rand(n, generator=g, device=dev) < p).nonzero().squeeze(1)
    if sel.numel() == 0:
        return x
    sigma = _uniform(sel.numel(), *spec.blur_sigma, g, dev)
    radius = int(math.ceil(3 * spec.blur_sigma[1]))
    t = torch.arange(-radius, radius + 1, device=dev, dtype=x.dtype)
    k = torch.exp(-(t.view(1, -1) ** 2) / (2 * sigma.view(-1, 1) ** 2))
    k = k / k.sum(1, keepdim=True)  # (m, K)
    xs = x.index_select(0, sel)
    m, c, h, w = xs.shape
    kk = k.repeat_interleave(c, dim=0)  # (m * c, K)
    y = xs.reshape(1, m * c, h, w)
    y = F.conv2d(F.pad(y, (radius, radius, 0, 0), mode="reflect"), kk.view(m * c, 1, 1, -1), groups=m * c)
    y = F.conv2d(F.pad(y, (0, 0, radius, radius), mode="reflect"), kk.view(m * c, 1, -1, 1), groups=m * c)
    x = x.clone()
    x.index_copy_(0, sel, y.view(m, c, h, w))
    return x


def _finish(x: Tensor, blur_p: float, solarize_p: float, spec: AugmentSpec, g: torch.Generator) -> Tensor:
    n, dev = x.shape[0], x.device
    x = color_jitter(x, spec, g)
    gray = torch.rand(n, generator=g, device=dev) < spec.gray_p
    x = torch.where(gray.view(-1, 1, 1, 1), _gray(x).expand_as(x), x)
    x = gaussian_blur(x, blur_p, spec, g)
    if solarize_p > 0:
        sol = (torch.rand(n, generator=g, device=dev) < solarize_p).view(-1, 1, 1, 1)
        x = torch.where(sol & (x >= 0.5), 1 - x, x)
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std


def multi_crop(img: Tensor, spec: AugmentSpec, g: torch.Generator) -> tuple[Tensor, Tensor]:
    """uint8 のタイル (B, 3, H, W) から，大きいクロップ (n_global * B, ...) と小さいクロップ (n_local * B, ...) を作る．"""
    x = img.float().div_(255)
    glob = []
    for v in range(spec.n_global):
        c = crop_views(x, spec.global_size, spec, g, spec.global_scale)
        blur_p = spec.blur_p[0] if v == 0 else spec.blur_p[1]
        glob.append(_finish(c, blur_p, spec.solarize_p if v == 1 else 0.0, spec, g))
    loc = [_finish(crop_views(x, spec.local_size, spec, g, spec.local_scale), spec.blur_p[2], 0.0, spec, g)
           for _ in range(spec.n_local)]
    return torch.cat(glob), torch.cat(loc)


@dataclass(frozen=True)
class PhotoSpec:
    """teacher と student に独立にかける写真の揺らぎ（幾何は変えない）．

    順に，HED の空間の染色の揺らぎ（濃度ごとに α∈[1−σ, 1+σ] 倍して β∈[−σ, σ] を足す．σ の単位は自然対数の光学濃度で，
    skimage.color.rgb2hed の濃度（−ln(rgb)/13.8）の約 14 倍の尺度．Tellez et al. 2019 の HED-light の σ 0.05 は skimage の単位なので，
    ここの 0.05 はそれより約 14 倍弱い），明るさ・コントラスト・彩度・色相の揺らぎ（確率 jitter_p），ガウスぼかし（確率 blur_p），
    JPEG の再圧縮の近似（確率 jpeg_p）．

    既定の強さの根拠: CA の学習で，同じタイルを独立に揺らした 2 枚から当てる検索の精度が学習とともに落ちた（脆さが育った）揺らぎと
    同じ種類と範囲にする．明るさ・コントラスト・彩度 ±0.2 は BYOL の値（0.4，0.4，0.2）の半分程度で，H&E の染色と撮像の違いの範囲．
    色相 ±0.03 は，色相が染色の種類を表す H&E では BYOL の 0.1 が強すぎるため．ぼかしの σ 0.1〜1.0 画素は，入力 112 の P8 で
    パッチの 1/8 までの焦点の違い．JPEG の品質 60〜95 は，スキャナーの SVS（JPEG で保存）の品質の範囲．HED（hed_sigma）は既定で切り，
    学習に入れない揺らぎとして脆さの評価に取っておく（学習と同じ族の揺らぎで脆さを測ると，学習した不変性を測ることになるため）．
    hed_scale は hed_sigma と別の，倍率だけの染色の揺らぎ（ヘマトキシリンとエオジンの濃度を独立に α 倍）．hed_sigma と併用すると，
    hed_sigma の揺らぎの後にかける．
    """
    hed_sigma: float = 0.0   # 既定では切る（学習に入れない揺らぎとして，脆さの評価に取っておく）
    hed_scale: float = 0.0   # ヘマトキシリンとエオジンの濃度だけを α∈[1−s, 1+s] 倍する（足す β はなく，DAB は変えない）．0 なら切る
    jitter_p: float = 0.8
    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.2
    hue: float = 0.03
    blur_p: float = 0.5
    blur_sigma: tuple[float, float] = (0.1, 1.0)
    jpeg_p: float = 0.5
    jpeg_quality: tuple[float, float] = (60.0, 95.0)


# Ruifrok と Johnston の染色ベクトル（skimage.color.rgb2hed と同じ，行が H・E・DAB の光学濃度）
_HED = ((0.65, 0.70, 0.29), (0.07, 0.99, 0.11), (0.27, 0.57, 0.78))


def hed_jitter(x: Tensor, sigma: float, g: torch.Generator) -> Tensor:
    """x (B, 3, H, W) の [0, 1] を光学濃度にし，染色の濃度ごとに α 倍して β を足して戻す（sigma 0 なら元のまま）．"""
    if sigma <= 0:
        return x
    n, dev = x.shape[0], x.device
    m = F.normalize(torch.tensor(_HED, device=dev, dtype=torch.float32), dim=1)  # (3 染色, 3 RGB)
    od = -torch.log(x.float().clamp_min(1e-6))  # (B, 3, H, W)
    conc = torch.einsum("brhw,rs->bshw", od, torch.linalg.inv(m))  # 染色の濃度
    alpha = _uniform(n * 3, 1 - sigma, 1 + sigma, g, dev).view(n, 3, 1, 1)
    beta = _uniform(n * 3, -sigma, sigma, g, dev).view(n, 3, 1, 1)
    od = torch.einsum("bshw,sr->brhw", conc * alpha + beta, m)
    return torch.exp(-od).clamp_(0, 1).to(x.dtype)


_JPEG_Y = (16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
           14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
           49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99)
_JPEG_C = (17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
           47, 66, 99, 99, 99, 99, 99, 99) + (99,) * 32


def hed_scale(x: Tensor, s: float, g: torch.Generator) -> Tensor:
    """x (B, 3, H, W) の [0, 1] を光学濃度にし，ヘマトキシリンとエオジンの濃度を画像ごとに独立に α∈[1−s, 1+s] 倍して戻す
    （DAB の濃度と，足す β はない．s 0 なら元のまま）．"""
    if s <= 0:
        return x
    n, dev = x.shape[0], x.device
    m = F.normalize(torch.tensor(_HED, device=dev, dtype=torch.float32), dim=1)
    od = -torch.log(x.float().clamp_min(1e-6))
    conc = torch.einsum("brhw,rs->bshw", od, torch.linalg.inv(m))
    alpha = torch.ones(n, 3, 1, 1, device=dev)
    alpha[:, :2] = _uniform(n * 2, 1 - s, 1 + s, g, dev).view(n, 2, 1, 1)
    od = torch.einsum("bshw,sr->brhw", conc * alpha, m)
    return torch.exp(-od).clamp_(0, 1).to(x.dtype)


def jpeg_like(x: Tensor, quality: Tensor) -> Tensor:
    """JPEG の再圧縮の近似（GPU）: YCbCr にし，色差を 2×2 で間引いて（戻すときは双線形，libjpeg の fancy upsampling に近い），8×8 の DCT を IJG の量子化表（品質 quality (B,)）で
    丸めて戻す．H と W は 16 の倍数．エントロピー符号化は損失がないので省く．"""
    b, _, h, w = x.shape
    dev = x.device
    if h % 16 or w % 16:
        raise ValueError(f"jpeg_like の画像の大きさは 16 の倍数: {h}×{w}")
    v = x.float() * 255
    r, gg, bb = v[:, 0], v[:, 1], v[:, 2]
    y = 0.299 * r + 0.587 * gg + 0.114 * bb
    cb = -0.168736 * r - 0.331264 * gg + 0.5 * bb + 128
    cr = 0.5 * r - 0.418688 * gg - 0.081312 * bb + 128
    q = quality.float().clamp(1, 100)
    scale = torch.where(q < 50, 5000 / q, 200 - 2 * q).view(b, 1, 1)  # IJG の品質から表の倍率（%）
    i = torch.arange(8, device=dev, dtype=torch.float32)
    d = torch.cos((2 * i.view(1, 8) + 1) * i.view(8, 1) * math.pi / 16) * torch.where(i == 0, math.sqrt(1 / 8), math.sqrt(2 / 8)).view(8, 1)

    def code(ch: Tensor, table: tuple) -> Tensor:
        t = ((torch.tensor(table, device=dev, dtype=torch.float32).view(1, 8, 8) * scale + 50) // 100).clamp(1, 255)
        hh, ww = ch.shape[-2:]
        blk = (ch - 128).view(b, hh // 8, 8, ww // 8, 8).permute(0, 1, 3, 2, 4)  # (B, hb, wb, 8, 8)
        coef = d @ blk @ d.T
        coef = torch.round(coef / t.view(b, 1, 1, 8, 8)) * t.view(b, 1, 1, 8, 8)
        return (d.T @ coef @ d).permute(0, 1, 3, 2, 4).reshape(b, hh, ww) + 128

    y = code(y, _JPEG_Y)
    sub = lambda c: F.avg_pool2d(c.unsqueeze(1), 2).squeeze(1)  # noqa: E731
    up = lambda c: F.interpolate(c.unsqueeze(1), scale_factor=2, mode="bilinear", align_corners=False).squeeze(1)  # noqa: E731
    cb = up(code(sub(cb), _JPEG_C)) - 128
    cr = up(code(sub(cr), _JPEG_C)) - 128
    out = torch.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], 1)
    return (out / 255).clamp_(0, 1).to(x.dtype)


def photometric(x: Tensor, photo: PhotoSpec, g: torch.Generator) -> Tensor:
    """x (B, 3, H, W) の [0, 1] に PhotoSpec の揺らぎを画像ごとに独立にかける（幾何は変えない）．"""
    n, dev = x.shape[0], x.device
    x = hed_jitter(x, photo.hed_sigma, g)
    x = hed_scale(x, photo.hed_scale, g)
    jit = AugmentSpec(jitter_p=photo.jitter_p, brightness=photo.brightness, contrast=photo.contrast,
                      saturation=photo.saturation, hue=photo.hue, blur_sigma=photo.blur_sigma)
    x = color_jitter(x, jit, g)
    x = gaussian_blur(x, photo.blur_p, jit, g)
    if photo.jpeg_p > 0:
        sel = (torch.rand(n, generator=g, device=dev) < photo.jpeg_p).nonzero().squeeze(1)
        if sel.numel():
            qual = _uniform(sel.numel(), *photo.jpeg_quality, g, dev)
            x = x.clone()
            x.index_copy_(0, sel, jpeg_like(x.index_select(0, sel), qual))
    return x


def single_view(img: Tensor, spec: AugmentSpec, g: torch.Generator, color: bool = True,
                photo: PhotoSpec | None = None) -> tuple[Tensor, Tensor]:
    """JEPA の系統の入力: uint8 のタイル (B, 3, H, W) から，大きいクロップと同じ切り出し（ECT・反転・回転）で 1 枚を作り，
    色の拡張をかけない画像（目標を作る側）と，色の揺らぎとグレースケール化だけをかけた画像（context の側）を返す．
    2 枚は同じ幾何で，``color`` が偽なら同じ画像になる．ぼかしとソラリゼーションはかけない．
    ``photo`` を与えると，目標を作る側と context の側に PhotoSpec の揺らぎを独立にかける（``color`` とは併用しない）．
    そのとき 1 枚目（目標を作る側）も揺らいだ画像になり，target encoder の出力，クラスタリング，Gram anchoring の錨の入力など，
    1 枚目から作るものはすべて揺らいだ画像で計算される．
    """
    c = crop_views(img.float().div_(255), spec.global_size, spec, g)
    mean = c.new_tensor(MEAN).view(1, 3, 1, 1)
    std = c.new_tensor(STD).view(1, 3, 1, 1)
    if photo is not None:
        if color:
            raise ValueError("indep_aug と color_context は併用しない")
        t = photometric(c, photo, g)
        s = photometric(c, photo, g)
        return (t - mean) / std, (s - mean) / std
    clean = (c - mean) / std
    if not color:
        return clean, clean
    x = color_jitter(c, spec, g)
    gray = torch.rand(x.shape[0], generator=g, device=x.device) < spec.gray_p
    x = torch.where(gray.view(-1, 1, 1, 1), _gray(x).expand_as(x), x)
    return clean, (x - mean) / std


def center_crop(img: Tensor, size: int = 224) -> Tensor:
    """評価の入力: uint8 のタイルの中央を size で切り出し（縮小しない），標準化した float．"""
    h, w = img.shape[-2:]
    top, left = (h - size) // 2, (w - size) // 2
    x = img[..., top:top + size, left:left + size].float().div_(255)
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std
