"""学習と評価のデータ．スライドの表と，シャードの中のタイルの位置の索引，学習用のタイルの流れ．

シャード（``shards/<split>/<magcode>/*.tar``）のメンバーは ``<キー>.jpg`` だけで，タイルの表
（``tiles/<split>/<magcode>/b<バッチ>.parquet``）の行の順がシャードの中の順と同じである．そこで各メンバーの位置を
表の ``jpeg_bytes`` から計算し（ヘッダ 512 バイト＋本体を 512 の倍数に切り上げ），tar を解析せずに ``pread`` で直接読む．

学習の流れ（``TrainStream``）:

- 倍率ごとに，割り当てられたシャードを順に読む流れを持つ．周ごとにシャードの順番を，種から決まる並べ替えで変える．
  シャードの中のタイルは作成のときに全スライドから混ぜてあるので，サンプル単位の混ぜ合わせはしない．
- タイルごとに，倍率の比率の確率で流れを選ぶ．予約した患者のスライドのタイルは読み飛ばす．
- 読み出しのワーカーは JPEG を CPU で展開し，バッチ（画素は uint8 のまま）と iBOT の隠し方を作って返す．
  各バッチに，そのバッチを作り終えた時点のワーカーの状態（流れの位置と乱数の状態）を付ける．学習の再開ではこれを使い，
  最後に使ったバッチの次から同じ順番で読み直す．
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, get_worker_info

from pathssl.masking import make_masks  # noqa: F401（隠し方の登録の表）

MAGCODES = ("m025", "m050", "m100", "m200")
MAG_NAMES = ("40x", "20x", "10x", "5x")
TAR_BLOCK = 512


# --------------------------------------------------------------------------- スライドの表


@dataclass
class SlideTable:
    """スライドの属性を，番号（int）の配列で持つ．名前は ``*_names``．"""

    slide_ids: np.ndarray  # (S,) str
    patient: np.ndarray
    project: np.ndarray
    organ: np.ndarray
    institution: np.ndarray
    bank: np.ndarray  # 組織バンクなど（標本を作った病院が分からない）
    scanner: np.ndarray  # 欠けているものは 1 つの水準
    year: np.ndarray  # 同じく
    split: np.ndarray  # 0 = 事前学習，1 = ホールドアウト
    patient_names: list[str]
    project_names: list[str]
    organ_names: list[str]
    institution_names: list[str]
    scanner_names: list[str]
    year_names: list[str]

    def __post_init__(self) -> None:
        self.index = {s: i for i, s in enumerate(self.slide_ids)}

    def __len__(self) -> int:
        return len(self.slide_ids)

    def lookup(self, slide_ids: Sequence[str]) -> np.ndarray:
        return np.array([self.index[s] for s in slide_ids], dtype=np.int64)


def _codes(values: pd.Series) -> tuple[np.ndarray, list[str]]:
    cat = pd.Categorical(values.astype("string").fillna("(なし)"))
    return np.asarray(cat.codes, dtype=np.int64), [str(c) for c in cat.categories]


def load_slide_table(data_root: str | Path) -> SlideTable:
    """``slides.parquet`` と施設名の対応表（``analysis/institution_map_v1.csv``．列 ``institution_raw``，``institution``，
    ``broker_bank_or_group``）から，タイルのあるスライドの表を作る．対応表が無ければ施設の名前をそのまま使い，組織バンクの
    印はすべて偽にする．"""
    root = Path(data_root)
    cols = ["slide_id", "patient_id", "project", "institution", "primary_site", "scanscope_id", "scan_date", "split",
            "n_written_m025", "n_written_m050", "n_written_m100", "n_written_m200"]
    s = pd.read_parquet(root / "slides.parquet", columns=cols)
    s = s[s[[f"n_written_{m}" for m in MAGCODES]].sum(axis=1) > 0].reset_index(drop=True)
    map_file = root / "analysis" / "institution_map_v1.csv"
    if map_file.is_file():
        imap = pd.read_csv(map_file)
        m = dict(zip(imap["institution_raw"], imap["institution"]))
        b = dict(zip(imap["institution_raw"], imap["broker_bank_or_group"]))
    else:
        m, b = {}, {}
    inst = s["institution"].map(m).fillna(s["institution"])
    year = pd.to_datetime(s["scan_date"], format="%m/%d/%y", errors="coerce").dt.year.astype("Int64").astype("string")
    project = s["project"].str.replace("TCGA-", "", regex=False)
    t = {}
    for name, values in [("patient", s["patient_id"]), ("project", project), ("organ", s["primary_site"]),
                         ("institution", inst), ("scanner", s["scanscope_id"]), ("year", year)]:
        t[name], t[f"{name}_names"] = _codes(values)
    return SlideTable(
        slide_ids=s["slide_id"].to_numpy(dtype=str),
        bank=s["institution"].map(b).fillna(False).astype(bool).to_numpy(dtype=bool),
        split=(s["split"] == "holdout").to_numpy(dtype=np.int64), **t)


def read_reserved(path: str | Path | None) -> set[str]:
    """予約の一覧（``reserved_patients.csv``．列 ``slide_ids`` はセミコロン区切り）のスライドの集合（``path`` が None なら空）．"""
    if path is None:
        return set()
    df = pd.read_csv(path)
    return {sid for ids in df["slide_ids"] for sid in str(ids).split(";") if sid}


# --------------------------------------------------------------------------- シャードの索引


@dataclass
class ShardIndex:
    """1 つの（分割，倍率）のシャードとタイルの位置．行はシャードの順，シャードの中の順に並ぶ．"""

    split: str
    magcode: str
    paths: list[Path]
    starts: np.ndarray  # (n_shards + 1,) 各シャードの最初の行
    offset: np.ndarray  # (n_rows,) 本体の位置（ヘッダの後）
    size: np.ndarray  # (n_rows,)
    slide: np.ndarray  # (n_rows,) スライドの番号（SlideTable）
    x: np.ndarray | None = None  # (n_rows,) タイルの左上の位置（level 0 の画素．``coords`` で読んだときだけ）
    y: np.ndarray | None = None
    side0: np.ndarray | None = None  # (n_rows,) タイルの一辺（level 0 の画素）

    @property
    def n_shards(self) -> int:
        return len(self.paths)

    def rows(self, shard: int) -> slice:
        return slice(int(self.starts[shard]), int(self.starts[shard + 1]))


def build_shard_index(data_root: str | Path, split: str, magcode: str, slides: SlideTable,
                      coords: bool = False) -> ShardIndex:
    """``coords`` なら，タイルの位置（``x``，``y``，``side0``）も読む．"""
    root = Path(data_root)
    files = sorted((root / "tiles" / split / magcode).glob("b*.parquet"))
    if not files:
        raise FileNotFoundError(f"タイルの表がない: {root / 'tiles' / split / magcode}")
    paths: list[Path] = []
    counts: list[int] = []
    sizes, slide_idx = [], []
    pos: dict[str, list[np.ndarray]] = {"x": [], "y": [], "side0": []}
    for f in files:
        cols = ["shard", "slide_id", "jpeg_bytes"] + (list(pos) if coords else [])
        t = pq.read_table(f, columns=cols, read_dictionary=["shard", "slide_id"])
        if coords:
            for k in pos:
                pos[k].append(t.column(k).to_numpy())
        shard = t.column("shard").combine_chunks()
        sid = t.column("slide_id").combine_chunks()
        size = t.column("jpeg_bytes").to_numpy().astype(np.int64)
        sid_map = slides.lookup(sid.dictionary.to_pylist())
        slide_idx.append(sid_map[sid.indices.to_numpy()])
        sizes.append(size)
        codes = shard.indices.to_numpy()
        names = shard.dictionary.to_pylist()
        # 行は shard の順に並んでいる（シャードごとに連続）
        change = np.flatnonzero(np.diff(codes)) + 1
        bounds = np.concatenate([[0], change, [len(codes)]])
        for a, b in zip(bounds[:-1], bounds[1:]):
            paths.append(root / "shards" / split / magcode / names[int(codes[a])])
            counts.append(int(b - a))
    size = np.concatenate(sizes)
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    member = TAR_BLOCK + ((size + TAR_BLOCK - 1) // TAR_BLOCK) * TAR_BLOCK
    offset = np.empty_like(size)
    for i in range(len(counts)):
        sl = slice(starts[i], starts[i + 1])
        c = np.cumsum(member[sl])
        offset[sl] = c - member[sl] + TAR_BLOCK
    extra = {}
    if coords:
        extra = {"x": np.concatenate(pos["x"]).astype(np.int64), "y": np.concatenate(pos["y"]).astype(np.int64),
                 "side0": np.concatenate(pos["side0"]).astype(np.float64)}
    return ShardIndex(split=split, magcode=magcode, paths=paths, starts=starts, offset=offset, size=size.astype(np.int64),
                      slide=np.concatenate(slide_idx).astype(np.int64), **extra)


class TileReader:
    """索引の行を指定してタイルの JPEG を読む（ファイルを開いたままにする数に上限を設ける）．"""

    def __init__(self, index: ShardIndex, max_open: int = 8):
        self.index = index
        self.max_open = max_open
        self._fds: dict[int, int] = {}

    def shard_of(self, row: int) -> int:
        return int(np.searchsorted(self.index.starts, row, side="right") - 1)

    def read(self, row: int, shard: int | None = None) -> bytes:
        if shard is None:
            shard = self.shard_of(row)
        fd = self._fds.get(shard)
        if fd is None:
            if len(self._fds) >= self.max_open:
                old = next(iter(self._fds))
                os.close(self._fds.pop(old))
            fd = os.open(self.index.paths[shard], os.O_RDONLY)
            self._fds[shard] = fd
        n = int(self.index.size[row])
        data = os.pread(fd, n, int(self.index.offset[row]))
        if len(data) != n:
            raise OSError(f"読めたバイト数が足りない: {self.index.paths[shard]} 行 {row}")
        return data

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()


def decode_jpeg(data: bytes) -> torch.Tensor:
    from torchvision.io import decode_jpeg as _decode

    return _decode(torch.frombuffer(bytearray(data), dtype=torch.uint8))


# --------------------------------------------------------------------------- 学習の流れ


class _MagStream:
    """1 つの倍率の，割り当てられたシャードを順に読む流れ．"""

    def __init__(self, index: ShardIndex, shards: np.ndarray, keep: np.ndarray, seed: int, worker: int, mag: int):
        self.index = index
        self.shards = shards
        self.keep = keep
        self.seed, self.worker, self.mag = seed, worker, mag
        self.reader = TileReader(index, max_open=2)
        self.pass_no, self.pos, self.row = 0, 0, -1
        self._order = self._make_order(0)

    def _make_order(self, pass_no: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, self.worker, self.mag, pass_no])
        return self.shards[rng.permutation(len(self.shards))]

    def state(self) -> dict:
        return {"pass": self.pass_no, "pos": self.pos, "row": self.row}

    def restore(self, st: dict) -> None:
        self.pass_no, self.pos, self.row = int(st["pass"]), int(st["pos"]), int(st["row"])
        self._order = self._make_order(self.pass_no)

    def next(self) -> tuple[bytes, int]:
        while True:
            shard = int(self._order[self.pos])
            rows = self.index.rows(shard)
            self.row = rows.start if self.row < 0 else self.row + 1
            if self.row >= rows.stop:
                self.pos += 1
                self.row = -1
                if self.pos >= len(self._order):
                    self.pass_no += 1
                    self.pos = 0
                    self._order = self._make_order(self.pass_no)
                continue
            if self.keep[self.row]:
                return self.reader.read(self.row, shard), int(self.index.slide[self.row])


class TrainStream(IterableDataset):
    """学習のバッチの流れ（``DataLoader(batch_size=None)`` で使う）．

    バッチは ``img`` (B, 3, H, W) uint8，``mag`` (B,)，``slide`` (B,)，隠し方（``pathssl.masking`` の登録の表の ``mask_kind`` の
    生成器が返すキー）と，``worker``・``state``．
    データ並列では，全 GPU の全ワーカーにシャードを重ならないように割り当てる．
    """

    def __init__(self, indexes: Sequence[ShardIndex], probs: Sequence[float], exclude: np.ndarray, batch_size: int,
                 seed: int, rank: int = 0, world: int = 1, mask_grid: int = 14, start: dict | None = None,
                 mask_kind: str = "ibot", mask_args: dict | None = None, worker_base: int | None = None,
                 worker_total: int | None = None):
        super().__init__()
        if len(indexes) != len(probs):
            raise ValueError("倍率の索引と確率の数が合わない")
        self.indexes = list(indexes)
        self.probs = np.asarray(probs, dtype=np.float64) / float(np.sum(probs))
        self.exclude = exclude  # (S,) bool．真のスライドのタイルは読まない
        self.batch_size = batch_size
        self.seed, self.rank, self.world = seed, rank, world
        self.mask_grid = mask_grid
        self.mask_kind = mask_kind
        self.mask_args = dict(mask_args or {})
        self.start = start or {}
        # 全 GPU のワーカーの合計を決めたとき（data.workers_total）の，この GPU の最初のワーカーの通し番号と合計
        self.worker_base, self.worker_total = worker_base, worker_total

    def __iter__(self) -> Iterator[dict]:
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info is not None else (0, 1)
        if self.worker_total is None:
            g, total = self.rank * nw + wid, self.world * nw
        else:
            g, total = self.worker_base + wid, self.worker_total
        torch.set_num_threads(1)
        streams = []
        for m, idx in enumerate(self.indexes):
            shards = np.arange(idx.n_shards)[np.arange(idx.n_shards) % total == g]
            if len(shards) == 0:
                raise RuntimeError(f"ワーカー {g} に割り当てる {idx.magcode} のシャードがない（ワーカーが多すぎる）")
            keep = ~self.exclude[idx.slide]
            streams.append(_MagStream(idx, shards, keep, self.seed, g, m))
        mag_rng = np.random.default_rng([self.seed, g, 1])
        mask_rng = np.random.default_rng([self.seed, g, 2])
        n_batches = 0
        st = self.start.get(g)
        if st is not None:
            for s, sst in zip(streams, st["streams"]):
                s.restore(sst)
            mag_rng.bit_generator.state = st["mag_rng"]
            mask_rng.bit_generator.state = st["mask_rng"]
            n_batches = int(st["batches"])
        while True:
            mags = mag_rng.choice(len(streams), size=self.batch_size, p=self.probs)
            imgs, slides = [], []
            for m in mags:
                data, slide = streams[m].next()
                imgs.append(decode_jpeg(data))
                slides.append(slide)
            masks = make_masks(self.mask_kind, self.mask_args, mask_rng, self.batch_size, self.mask_grid)
            n_batches += 1
            yield {
                "img": torch.stack(imgs),
                "mag": torch.from_numpy(mags.astype(np.int64)),
                "slide": torch.tensor(slides, dtype=torch.int64),
                **masks,
                "worker": g,
                "state": {"streams": [s.state() for s in streams], "mag_rng": mag_rng.bit_generator.state,
                          "mask_rng": mask_rng.bit_generator.state, "batches": n_batches},
            }
