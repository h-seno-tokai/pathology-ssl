"""隠し方．iBOT のブロック状の隠し方と，I-JEPA の系譜の 5 つ（I-JEPA の multi-block，CAPI の逆ブロック＋roll，SimMIM の
無作為の塊＋roll，市松，BEiT 型の長方形でちょうどの枚数＋roll）．

iBOT: 大きいクロップごとに，確率 0.5 で隠さず，確率 0.5 で 0.1〜0.5 から一様に選んだ割合のパッチをブロック状に隠す．
ブロック状の隠し方は BEiT の方法: 面積（最小 4 パッチ）と縦横比（0.3〜1/0.3 の対数一様）を引いて長方形を置くことを，
目標の枚数に達するまで繰り返す（重なった分は数えない）．

I-JEPA の系譜の隠し方は，パッチの番号（行 × grid + 列．ViT のパッチの並びと同じ）の np.int64 の配列を返す．
バッチの中で数をそろえるので，そのまま積み重ねて encoder の ``keep`` や予測器に渡せる．
"""

from __future__ import annotations

import math

import numpy as np


def block_mask(rng: np.random.Generator, grid: int, n_mask: int, min_patches: int = 4,
               min_aspect: float = 0.3) -> np.ndarray:
    """grid × grid の中で n_mask 枚前後をブロック状に隠した真偽の配列（真が隠す）．"""
    mask = np.zeros((grid, grid), dtype=bool)
    log_aspect = (math.log(min_aspect), math.log(1 / min_aspect))
    count = 0
    while count < n_mask:
        room = n_mask - count
        added = 0
        for _ in range(10):
            area = rng.uniform(min(min_patches, room), room)
            aspect = math.exp(rng.uniform(*log_aspect))
            h = int(round(math.sqrt(area * aspect)))
            w = int(round(math.sqrt(area / aspect)))
            if 0 < h < grid and 0 < w < grid:
                top = int(rng.integers(0, grid - h + 1))
                left = int(rng.integers(0, grid - w + 1))
                block = mask[top:top + h, left:left + w]
                new = h * w - int(block.sum())
                if 0 < new <= room:
                    block[:] = True
                    added = new
                    break
        if added == 0:
            break
        count += added
    return mask


def ibot_masks(rng: np.random.Generator, n_crops: int, grid: int = 14, prob: float = 0.5,
               ratio: tuple[float, float] = (0.1, 0.5)) -> np.ndarray:
    """大きいクロップ n_crops 枚ぶんの隠し方 (n_crops, grid * grid)．"""
    out = np.zeros((n_crops, grid * grid), dtype=bool)
    for i in range(n_crops):
        if rng.random() < prob:
            n = int(round(rng.uniform(*ratio) * grid * grid))
            out[i] = block_mask(rng, grid, n).reshape(-1)
    return out


# ---------------------------------------------------------------------- I-JEPA の系譜


def _block_hw(area: float, aspect: float, grid: int) -> tuple[int, int]:
    """面積 area，縦横比 aspect（縦 / 横）に近い長方形の縦と横（1〜grid に収める）．

    縦を sqrt(area × aspect) の丸めで決め，横は area / 縦 の丸めにする（縦と横を別々に丸めると，14 × 14 の格子では
    面積が 0.15 倍の 29.4 枚に対して 5 × 5 = 25 枚まで小さくなり，バッチの最小に合わせる目標の数が下がる）．
    """
    h = min(max(int(round(math.sqrt(area * aspect))), 1), grid)
    w = min(max(int(round(area / h)), 1), grid)
    return h, w


def _place(rng: np.random.Generator, grid: int, h: int, w: int) -> np.ndarray:
    """h × w の長方形を格子の中の無作為な位置に置いた真偽の配列 (grid, grid)．"""
    m = np.zeros((grid, grid), dtype=bool)
    top = int(rng.integers(0, grid - h + 1))
    left = int(rng.integers(0, grid - w + 1))
    m[top:top + h, left:left + w] = True
    return m


def _subset(rng: np.random.Generator, idx: np.ndarray, k: int) -> np.ndarray:
    """番号の列 idx から k 個を無作為に選び，昇順に並べる．"""
    if len(idx) > k:
        idx = rng.choice(idx, size=k, replace=False)
    return np.sort(idx)


def multiblock_masks(rng: np.random.Generator, n: int, grid: int = 14, n_targets: int = 4,
                     target_scale: tuple[float, float] = (0.15, 0.2), target_aspect: tuple[float, float] = (0.75, 1.5),
                     context_scale: tuple[float, float] = (0.85, 1.0), min_context: float = 0.1,
                     max_tries: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """I-JEPA の multi-block の隠し方．context の番号 (n, Nc) と目標の番号 (n, n_targets, Nt) を返す．

    画像ごとに，目標のブロックを n_targets 個（面積は格子の target_scale 倍，縦横比は target_aspect の一様．重なってよい），
    次に context のブロックを 1 つ（面積は context_scale 倍，縦横比 1）引き，context からどれかの目標に入るパッチを除く．
    除いた後の context が格子の min_context 倍（切り上げ，1 以上．14 × 14 で 20 個）より少なければ，その画像の目標と
    context を引き直す（既定の設定では，切り詰める前の context は 1 枚あたり 30 個を下回らないので，引き直しは起きない）．
    バッチの中で数をそろえるため，context は最小の Nc 個に，目標は（画像とブロックのすべての中で）最小の Nt 個に，
    無作為に選んで切り詰める．番号はそれぞれ昇順．
    """
    total = grid * grid
    lower = max(1, math.ceil(min_context * total))
    ctxs: list[np.ndarray] = []
    tgts: list[list[np.ndarray]] = []
    for _ in range(n):
        for _ in range(max_tries):
            blocks = []
            for _ in range(n_targets):
                h, w = _block_hw(rng.uniform(*target_scale) * total, rng.uniform(*target_aspect), grid)
                blocks.append(_place(rng, grid, h, w))
            side = min(max(int(round(math.sqrt(rng.uniform(*context_scale) * total))), 1), grid)
            ctx = _place(rng, grid, side, side) & ~np.logical_or.reduce(blocks)
            if ctx.sum() >= lower:
                break
        else:
            raise RuntimeError(f"{max_tries} 回引いても context が {lower} 個に届かない（隠し方の設定を見直す）")
        ctxs.append(np.flatnonzero(ctx))
        tgts.append([np.flatnonzero(b) for b in blocks])
    nc = min(len(c) for c in ctxs)
    nt = min(len(t) for ts in tgts for t in ts)
    context = np.stack([_subset(rng, c, nc) for c in ctxs]).astype(np.int64)
    target = np.stack([np.stack([_subset(rng, t, nt) for t in ts]) for ts in tgts]).astype(np.int64)
    return context, target


def inverse_block_masks(rng: np.random.Generator, n: int, grid: int = 14, mask_ratio: float = 0.65,
                        aspect: tuple[float, float] = (0.5, 2.0)) -> tuple[np.ndarray, np.ndarray]:
    """CAPI の逆ブロック＋roll の隠し方．見える番号 (n, Nv)（昇順）と隠す番号 (n, Nm)（無作為な順）を返す．

    見せる領域は 1 つの長方形で，枚数は Nv = round((1 − mask_ratio) × grid²) にそろえる: 縦横比（aspect の対数一様）から
    面積が Nv 以上になる長方形を作り，ラスタ順で Nv 個を超える分を右下の端から切る．これを格子の上でランダムに巡回シフトする
    （どの位置も同じ確率で隠れるようにする）．残りを隠す．隠す番号は無作為な順に並べるので，先頭の k 個をとると
    隠した位置から無作為に k 個を選んだことになる（CAPI は隠した位置の一部だけを予測する）．
    """
    total = grid * grid
    n_vis = min(max(int(round((1 - mask_ratio) * total)), 1), total)
    log_aspect = (math.log(aspect[0]), math.log(aspect[1]))
    vis, hid = [], []
    for _ in range(n):
        a = math.exp(rng.uniform(*log_aspect))
        h = min(max(int(round(math.sqrt(n_vis * a))), 1), grid)
        w = min(math.ceil(n_vis / h), grid)
        h = math.ceil(n_vis / w)  # 横が格子で切られたときは縦を伸ばし，面積を n_vis 以上にする
        rect = np.zeros(h * w, dtype=bool)
        rect[:n_vis] = True
        m = np.zeros((grid, grid), dtype=bool)
        m[:h, :w] = rect.reshape(h, w)
        m = np.roll(m, (int(rng.integers(grid)), int(rng.integers(grid))), axis=(0, 1)).reshape(-1)
        vis.append(np.flatnonzero(m))
        hid.append(rng.permutation(np.flatnonzero(~m)))
    return np.stack(vis).astype(np.int64), np.stack(hid).astype(np.int64)


def inverse_block_masks_capi(rng: np.random.Generator, n: int, grid: int = 14, mask_ratio: float = 0.65,
                             aspect: tuple[float, float] = (0.5, 2.0), roll: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """CAPI の公開コードの逆ブロック（``data.py`` の ``InverseBlockMasking`` と ``collate_data_and_cast``）．返す形は
    ``inverse_block_masks`` と同じ（見える番号は昇順，隠す番号は無作為な順）．

    隠す数は int(N × mask_ratio)，見せる数は N − int(N × mask_ratio)．見せる領域の縦横比は aspect の対数一様だが，範囲を
    [max(log a_min, log(Nv / grid²)), min(log a_max, log(grid² / (Nv + 1e−5)))] に狭める．縦 h = ceil√(Nv·a)，
    横 w = ceil√(Nv / a) の長方形を置き（左上は 0〜grid − h，0〜grid − w の一様），その中のラスタ順の先頭 Nv 個を見せる．
    roll なら格子の上で巡回シフトする（0〜grid − 1 の一様）．乱数を引く順は公開コードと同じ（縦横比，上，左，縦のずらし，
    横のずらし．公開コードは Python の random で，ここは rng．一様の整数は両端を含む）．
    """
    total = grid * grid
    n_masked = int(total * mask_ratio)
    n_vis = total - n_masked
    log_aspect = (math.log(aspect[0]), math.log(aspect[1]))
    vis, hid = [], []
    for _ in range(n):
        m = np.zeros((grid, grid), dtype=bool)
        if n_vis > 0:
            lo = max(log_aspect[0], np.log(n_vis / (grid ** 2)))
            hi = min(log_aspect[1], np.log(grid ** 2 / (n_vis + 1e-5)))
            a = math.exp(rng.uniform(lo, hi))
            h = int(np.ceil(math.sqrt(n_vis * a)))
            w = int(np.ceil(math.sqrt(n_vis / a)))
            top = int(rng.integers(0, grid - h + 1))
            left = int(rng.integers(0, grid - w + 1))
            m[top:top + h, left:left + w] = True
            ids = np.where(m.flatten())[0][:n_vis]
            m = np.zeros(total, dtype=bool)
            m[ids] = True
            m = m.reshape(grid, grid)
            if roll:
                sx = int(rng.integers(0, grid))
                sy = int(rng.integers(0, grid))
                m = np.roll(m, (sx, sy), (0, 1))
        m = m.reshape(-1)
        vis.append(np.flatnonzero(m))
        hid.append(rng.permutation(np.flatnonzero(~m)))
    return np.stack(vis).astype(np.int64), np.stack(hid).astype(np.int64)


def random_square_masks(rng: np.random.Generator, n: int, grid: int = 16, mask_ratio: float = 0.5, block_size: int = 2,
                        roll: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """SimMIM の無作為の隠し方を block_size × block_size の塊で行い，roll をかける．返す形は ``inverse_block_masks`` と同じ
    （見える番号 (n, Nv) は昇順，隠す番号 (n, Nm) は無作為な順）．

    画像ごとに: grid × grid を左上から block_size × block_size の塊に区切り（grid を割り切らなければ右と下の端の塊は欠ける），
    塊を無作為な順（``rng.permutation``）に並べ，その順に塊の中のパッチ（ラスタ順）を数えて先頭の round(grid² × mask_ratio)
    枚を隠す（最後の塊は一部だけ）．roll なら格子の上で一様に巡回シフトする（縦のずらし，横のずらしの順に 0〜grid − 1 の
    一様の整数）ので，どの位置も同じ確率で隠れる．最後に隠した番号を ``rng.permutation`` で無作為な順に並べる（先頭の k 個を
    とると隠した位置から無作為に k 個を選んだことになる．``inverse_block_masks`` と同じ）．
    """
    if block_size < 1:
        raise ValueError(f"block_size は 1 以上: {block_size}")
    total = grid * grid
    n_masked = int(round(total * mask_ratio))
    if not 0 < n_masked < total:
        raise ValueError(f"隠す枚数 round({total} × {mask_ratio}) = {n_masked} は 1 以上 {total - 1} 以下")
    nb = math.ceil(grid / block_size)
    vis, hid = [], []
    for _ in range(n):
        order: list[int] = []
        for u in rng.permutation(nb * nb):
            y0, x0 = (int(u) // nb) * block_size, (int(u) % nb) * block_size
            order += [y * grid + x for y in range(y0, min(y0 + block_size, grid))
                      for x in range(x0, min(x0 + block_size, grid))]
        m = np.zeros(total, dtype=bool)
        m[order[:n_masked]] = True
        m = m.reshape(grid, grid)
        if roll:
            m = np.roll(m, (int(rng.integers(grid)), int(rng.integers(grid))), (0, 1))
        m = m.reshape(-1)
        vis.append(np.flatnonzero(~m))
        hid.append(rng.permutation(np.flatnonzero(m)))
    return np.stack(vis).astype(np.int64), np.stack(hid).astype(np.int64)


def checkerboard_masks(rng: np.random.Generator, n: int, grid: int = 16, mask_ratio: float = 0.5,
                       roll: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """市松の隠し方．返す形は ``random_square_masks`` と同じ（見える番号 (n, Nv) は昇順，隠す番号 (n, Nm) は無作為な順）．

    格子の位置を，左上の角を含む組 A（行と列の番号の和が偶数）と含まない組 B（奇数）に分ける．画像ごとに A か B を確率 1/2 で
    選び（``rng.random() < 0.5`` なら A），隠す枚数 n = round(grid² × mask_ratio) のうち min(n, 組の数) か所を選んだ組から
    無作為に（``rng.choice``，重複なし）選ぶ．n が組の数を超えれば，もう一方の組から残りを無作為に足す．roll はかけない
    （A と B の選び方で，どの位置も同じ確率で隠れる）．最後に隠した番号を ``rng.permutation`` で無作為な順に並べる．
    ``roll`` は false だけを受け取る（base.yaml の mask の節の ``roll: true`` が重なって黙って通らないよう，設定に
    ``roll: false`` を書かせるための引数．true なら止める）．
    """
    if roll:
        raise ValueError("市松は roll をかけない（設定の mask に roll: false を書く）")
    total = grid * grid
    n_masked = int(round(total * mask_ratio))
    if not 0 < n_masked < total:
        raise ValueError(f"隠す枚数 round({total} × {mask_ratio}) = {n_masked} は 1 以上 {total - 1} 以下")
    idx = np.arange(total)
    parity = (idx // grid + idx % grid) % 2
    groups = (idx[parity == 0], idx[parity == 1])  # A（左上の角を含む），B
    vis, hid = [], []
    for _ in range(n):
        first = 0 if rng.random() < 0.5 else 1
        own, other = groups[first], groups[1 - first]
        k = min(n_masked, len(own))
        picked = [rng.choice(own, size=k, replace=False)]
        if n_masked > k:
            picked.append(rng.choice(other, size=n_masked - k, replace=False))
        m = np.zeros(total, dtype=bool)
        m[np.concatenate(picked)] = True
        vis.append(np.flatnonzero(~m))
        hid.append(rng.permutation(np.flatnonzero(m)))
    return np.stack(vis).astype(np.int64), np.stack(hid).astype(np.int64)


def beit_mask_exact(rng: np.random.Generator, grid: int, n_masked: int, min_patches: int = 16, min_aspect: float = 0.3,
                    max_tries: int = 1000) -> tuple[np.ndarray, int]:
    """BEiT 型の長方形（``block_mask``．面積は min_patches 以上を基本に，残りの枚数が min_patches を下回ると端数を小さい
    長方形で埋める．縦横比 min_aspect〜1/min_aspect）で，ちょうど n_masked 枚を隠した真偽の配列 (grid, grid) と，作った回数
    （1 なら作り直しなし）．``block_mask`` は残りの枚数を超えない長方形だけを置くので隠す枚数は n_masked を超えない．
    届かずに止まったら，その画像を初めから作り直す（max_tries 回で止める）．"""
    for tries in range(1, max_tries + 1):
        m = block_mask(rng, grid, n_masked, min_patches=min_patches, min_aspect=min_aspect)
        if int(m.sum()) == n_masked:
            return m, tries
    raise RuntimeError(f"{max_tries} 回作っても BEiT 型で {n_masked} 枚ちょうどに届かない（grid {grid}）")


def beit_masks(rng: np.random.Generator, n: int, grid: int = 16, mask_ratio: float = 0.5, roll: bool = True,
               min_patches: int = 16, min_aspect: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """BEiT 型の長方形でちょうど round(grid² × mask_ratio) 枚を隠し（``beit_mask_exact``），roll をかける．返す形は
    ``random_square_masks`` と同じ（見える番号は昇順，隠す番号は無作為な順）．roll は ``random_square_masks`` と同じ
    （縦のずらし，横のずらしの順に 0〜grid − 1 の一様の整数）．長方形は格子の中に置くので，roll なしだと中央が隠れやすい．"""
    total = grid * grid
    n_masked = int(round(total * mask_ratio))
    if not 0 < n_masked < total:
        raise ValueError(f"隠す枚数 round({total} × {mask_ratio}) = {n_masked} は 1 以上 {total - 1} 以下")
    vis, hid = [], []
    for _ in range(n):
        m, _ = beit_mask_exact(rng, grid, n_masked, min_patches=min_patches, min_aspect=min_aspect)
        if roll:
            m = np.roll(m, (int(rng.integers(grid)), int(rng.integers(grid))), (0, 1))
        m = m.reshape(-1)
        vis.append(np.flatnonzero(~m))
        hid.append(rng.permutation(np.flatnonzero(m)))
    return np.stack(vis).astype(np.int64), np.stack(hid).astype(np.int64)
