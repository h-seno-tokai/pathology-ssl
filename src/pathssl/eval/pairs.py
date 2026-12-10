"""倍率の違う親と子のタイルの組と，その特徴の取り出し（``pathssl-eval scale-pairs``）．

- 格子: 倍率ごとのタイルの格子は入れ子で，タイルのマスは ``(round(x / side0), round(y / side0))``．倍率が 2^Δ 倍違う親の
  マスは，子のマスを 2^Δ で割って切り捨てたもの．親の ``side0`` が子の 2^Δ 倍（1% 以内）でない組は使わない．
- 組: 4 倍率がそろうスライドで，(子の倍率，親の倍率) ごと（既定は 40x と 10x，20x と 5x）に，親と隣（親の 8 近傍のマスのうち，
  同じスライドの表にあるもの）を持つ子を，スライドごとに最大 ``n_per`` 個選ぶ．隣はあるもののうちから 1 つ選ぶ．
  どちらもスライドと倍率から決まる種で選ぶので，モデルや実行の順によらない．
- 画像: 子は評価と同じく中央の 224×224．親と隣は，子の中心に合わせた 224×224 を，タイルからはみ出さないよう寄せて切る
  （隣は親と同じ位置で切る）．標準化は評価と同じ（``center_crop``）．
- 出力: 組の表（``pairs``．numpy の配列の辞書）と，特徴の種類（``features.FEATURE_KEYS``）ごとの子，親，隣の特徴（float16）．
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from pathssl.eval.encoders import encode
from pathssl.eval.features import feature_kinds, readout_of, token_features
from pathssl.backbone import ViT
from pathssl.train.augment import center_crop
from pathssl.train.data import MAGCODES, ShardIndex, TileReader, decode_jpeg

COMBOS = (("m025", "m100"), ("m050", "m200"))
TILE = 392
CROP = 224
PAIR_ROLES = ("child", "parent", "neighbor")
NEIGHBORS = tuple((dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dx, dy) != (0, 0))


def grid_cells(index: ShardIndex) -> tuple[np.ndarray, np.ndarray]:
    """各行のタイルの格子のマス．"""
    return np.rint(index.x / index.side0).astype(np.int64), np.rint(index.y / index.side0).astype(np.int64)


def _key(slide: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    # マスの番号は 0 以上（隣を引くときは -1 もある）で 2^20 未満
    return (slide.astype(np.int64) << 42) | ((gx + 1) << 21) | (gy + 1)


class _CellLookup:
    """(スライド, マス) から索引の行を引く（なければ -1）．"""

    def __init__(self, index: ShardIndex):
        gx, gy = grid_cells(index)
        keys = _key(index.slide, gx, gy)
        self.order = np.argsort(keys, kind="stable")
        self.keys = keys[self.order]

    def __call__(self, slide: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
        if len(self.keys) == 0:
            return np.full(len(slide), -1, dtype=np.int64)
        q = _key(slide, gx, gy)
        i = np.clip(np.searchsorted(self.keys, q), 0, len(self.keys) - 1)
        return np.where(self.keys[i] == q, self.order[i], -1)


def crop_offset(child_x: np.ndarray, child_side0: np.ndarray, parent_x: np.ndarray, parent_side0: np.ndarray,
                tile: int = TILE, crop: int = CROP) -> np.ndarray:
    """親のタイルの中で，子の中心に合わせた crop×crop の左（上）の位置（画素．タイルからはみ出さないよう寄せる）．"""
    u = (child_x + child_side0 / 2 - parent_x) / parent_side0 * tile
    return np.clip(np.rint(u - crop / 2), 0, tile - crop).astype(np.int64)


def _rng(seed: int, child: str, parent: str, slide: int) -> np.random.Generator:
    h = hashlib.sha256(f"{seed}|{child}|{parent}|{slide}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def slides_with_all_mags(indexes: dict[str, ShardIndex]) -> np.ndarray:
    """4 倍率がそろうスライドの番号（昇順）．"""
    out = np.unique(indexes[MAGCODES[0]].slide)
    for m in MAGCODES[1:]:
        out = np.intersect1d(out, indexes[m].slide)
    return out


def make_pairs(indexes: dict[str, ShardIndex], slides: Sequence[int] | None = None, n_per: int = 64, seed: int = 0,
               combos: Sequence[tuple[str, str]] = COMBOS, tile: int = TILE, crop: int = CROP) -> dict[str, np.ndarray]:
    """親と子と隣の組の表．索引は位置（``x``，``y``，``side0``）を持つもの（``build_shard_index(..., coords=True)``）．

    列は ``slide``，``child_mag``・``parent_mag``（``MAGCODES`` の番号），``child``・``parent``・``neighbor``（索引の行），
    ``dx``・``dy``（親から見た隣の向き），``left``・``top``（親と隣のタイルの中で切る位置）．
    """
    present = slides_with_all_mags(indexes)
    if slides is not None:
        present = np.intersect1d(present, np.asarray(slides, dtype=np.int64))
    cols: dict[str, list[np.ndarray]] = {k: [] for k in ("slide", "child_mag", "parent_mag", "child", "parent",
                                                        "neighbor", "dx", "dy", "left", "top")}
    for cm, pm in combos:
        ci, pi = MAGCODES.index(cm), MAGCODES.index(pm)
        f = 2 ** (pi - ci)
        c, p = indexes[cm], indexes[pm]
        crow = np.flatnonzero(np.isin(c.slide, present))
        cs = c.slide[crow]
        gx, gy = grid_cells(c)
        px, py = gx[crow] // f, gy[crow] // f
        look = _CellLookup(p)
        par = look(cs, px, py)
        ok = par >= 0
        ratio = np.where(ok, p.side0[np.maximum(par, 0)] / c.side0[crow], 0.0)
        ok &= np.abs(ratio / f - 1) < 0.01
        nb = np.stack([look(cs, px + dx, py + dy) for dx, dy in NEIGHBORS], 1)
        cand = np.flatnonzero(ok & (nb >= 0).any(1))
        order = cand[np.argsort(cs[cand], kind="stable")]
        u, start = np.unique(cs[order], return_index=True)
        for s, a, b in zip(u, start, np.append(start[1:], len(order))):
            rows = np.sort(order[a:b])
            rng = _rng(seed, cm, pm, int(s))
            if len(rows) > n_per:
                rows = np.sort(rng.choice(rows, size=n_per, replace=False))
            score = rng.random((len(rows), len(NEIGHBORS)))
            score[nb[rows] < 0] = -1.0
            d = score.argmax(1)
            cols["slide"].append(np.full(len(rows), s, dtype=np.int64))
            cols["child_mag"].append(np.full(len(rows), ci, dtype=np.int64))
            cols["parent_mag"].append(np.full(len(rows), pi, dtype=np.int64))
            cols["child"].append(crow[rows])
            cols["parent"].append(par[rows])
            cols["neighbor"].append(nb[rows, d])
            cols["dx"].append(np.array([NEIGHBORS[i][0] for i in d], dtype=np.int64))
            cols["dy"].append(np.array([NEIGHBORS[i][1] for i in d], dtype=np.int64))
            ch, pr = crow[rows], par[rows]
            cols["left"].append(crop_offset(c.x[ch], c.side0[ch], p.x[pr], p.side0[pr], tile, crop))
            cols["top"].append(crop_offset(c.y[ch], c.side0[ch], p.y[pr], p.side0[pr], tile, crop))
    return {k: np.concatenate(v) if v else np.zeros(0, dtype=np.int64) for k, v in cols.items()}


class _PairTiles(Dataset):
    """組ごとに，子，親，隣の切り出し (3, 3, crop, crop)（uint8）を返す．"""

    def __init__(self, indexes: dict[str, ShardIndex], pairs: dict[str, np.ndarray], tile: int = TILE,
                 crop: int = CROP):
        self.indexes = indexes
        self.pairs = pairs
        self.tile, self.crop = tile, crop
        self.readers: dict[str, TileReader] | None = None

    def __len__(self) -> int:
        return len(self.pairs["child"])

    def _read(self, mag: str, row: int) -> torch.Tensor:
        img = decode_jpeg(self.readers[mag].read(row))
        if img.shape[-2:] != (self.tile, self.tile):
            raise ValueError(f"タイルの大きさが {self.tile} でない: {mag} 行 {row} {tuple(img.shape)}")
        return img

    def __getitem__(self, i: int) -> torch.Tensor:
        if self.readers is None:
            self.readers = {m: TileReader(idx, max_open=4) for m, idx in self.indexes.items()}
        p = self.pairs
        cm, pm = MAGCODES[int(p["child_mag"][i])], MAGCODES[int(p["parent_mag"][i])]
        k = self.crop
        a = (self.tile - k) // 2
        left, top = int(p["left"][i]), int(p["top"][i])
        child = self._read(cm, int(p["child"][i]))[:, a:a + k, a:a + k]
        parent = self._read(pm, int(p["parent"][i]))[:, top:top + k, left:left + k]
        nb = self._read(pm, int(p["neighbor"][i]))[:, top:top + k, left:left + k]
        return torch.stack([child, parent, nb])


@torch.no_grad()
def extract_pairs(backbone: ViT, indexes: dict[str, ShardIndex], pairs: dict[str, np.ndarray], device: torch.device,
                  iters: int | None = None, batch: int = 128, workers: int = 8, tile: int = TILE,
                  crop: int = CROP) -> dict:
    """組の子，親，隣の特徴．``batch`` は組の数（画像はその 3 倍）．"""
    if backbone.moe_layers():  # 振り分けは記録しない（MoE の層を持たない包みは moe_layers だけを持つ）
        backbone.set_route_recording(False)
    kinds = feature_kinds(backbone)
    loader = DataLoader(_PairTiles(indexes, pairs, tile, crop), batch_size=batch, num_workers=workers,
                        pin_memory=device.type == "cuda")
    feats: dict[str, list[torch.Tensor]] = {k: [] for k in kinds}
    for img in loader:
        b = img.shape[0]
        x = center_crop(img.to(device, non_blocking=True).view(-1, 3, crop, crop), crop)
        o = encode(backbone, x, iters=iters)
        for k, f in token_features(o, kinds).items():
            feats[k].append(f.half().cpu().view(b, 3, -1))
    feat = {}
    d = backbone.spec.width
    for k, v in feats.items():
        f = torch.cat(v) if v else torch.zeros(0, 3, d, dtype=torch.float16)
        feat[k] = {r: f[:, i].contiguous() for i, r in enumerate(PAIR_ROLES)}
    return {"pairs": pairs, "iters": iters, "readout": readout_of(backbone), "feat": feat}
