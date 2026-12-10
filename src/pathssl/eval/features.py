"""評価のための特徴とルーティングの取り出し．

- タイル: 各スライドから倍率ごとに 64 枚（スライドと倍率から決まる種で選ぶ．64 枚に満たなければ全部）．
  392×392 のタイルの中央の 224×224 を切り出して入力する（縮小しない）．
- モデル: 保存した teacher（``teacher_*.pt``）の backbone．Recurrent Depth のモデルは反復回数ごとに特徴を出す．
  外のモデル（``kind`` が ``pathssl.eval.encoders.TIMM_KINDS`` のもの）も通せる（特徴は CLS とパッチの平均．ルーティングなし）．
  CAPI 型（``ssl.method`` が ``capi``）で teacher に predictor（student の predictor の EMA）を保存したものは，
  readout を上書きしなければ ``pred``（predictor の最初のブロックで束ねる．CAPI の 4.4 節）にする．
- 特徴の種類（``FEATURE_KEYS``）: ``cls`` は ViT の出力の ``cls``（readout．構成の ``readout`` が ``mean`` ならパッチの平均），
  ``patch`` はパッチのトークンの平均，``token`` は本物の CLS のトークン（readout が CLS でないときだけ）．
- 出力（``torch.save``）: タイルごとの特徴（float16）とスライドと索引の行，(スライド, 倍率) ごとの特徴の平均，
  MoE のモデルではブロック（と反復）ごとの (スライド, 倍率) × エキスパートの選ばれた回数（パッチのトークンの上位 k 個）．
  ``tiles[倍率]`` の ``feat``，``feat_patch``，``feat_token`` が種類ごとのタイルの特徴で，``mean``，``mean_patch``，
  ``mean_token`` が (スライド, 倍率) ごとの平均．
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from pathssl.backbone import ViT, build_vit, capi_layout, spec_from_dict
from pathssl.ssl.predictor import capi_predictor
from pathssl.train.augment import center_crop
from pathssl.train.config import deep_merge
from pathssl.train.schema import as_current
from pathssl.train.data import MAGCODES, ShardIndex, TileReader, decode_jpeg

# 特徴の種類 → タイルの特徴のキー（``tiles[倍率]`` の中）と，(スライド, 倍率) ごとの平均のキー（出力の最上位）
FEATURE_KEYS = {"cls": ("feat", "mean"), "patch": ("feat_patch", "mean_patch"), "token": ("feat_token", "mean_token")}


def readout_of(backbone: ViT) -> str:
    return getattr(backbone.spec, "readout", "cls")


def feature_kinds(backbone: ViT) -> tuple[str, ...]:
    """保存する特徴の種類．readout が CLS でなければ，本物の CLS のトークンも保存する（CLS を持たない capi の backbone を除く）．"""
    if readout_of(backbone) == "cls" or getattr(backbone, "cls_token", None) is None:
        return ("cls", "patch")
    return ("cls", "patch", "token")


def token_features(out: dict, kinds: Sequence[str]) -> dict[str, torch.Tensor]:
    """ViT の出力から種類ごとの特徴 (B, D) を取り出す（float32）．"""
    f = {"cls": out["cls"], "patch": out["patch"].float().mean(1), "token": out.get("cls_token", out["cls"])}
    return {k: f[k].float() for k in kinds}


def pick_tiles(index: ShardIndex, slides: Sequence[int], n: int = 64, seed: int = 0) -> np.ndarray:
    """各スライドの行から n 個を選ぶ（スライドと倍率から決まる種で選ぶので，モデルや実行の順によらない）．"""
    order = np.argsort(index.slide, kind="stable")
    sorted_slides = index.slide[order]
    out = []
    for s in slides:
        a, b = np.searchsorted(sorted_slides, [s, s + 1])
        rows = np.sort(order[a:b])
        if len(rows) > n:
            h = hashlib.sha256(f"{seed}|{index.magcode}|{int(s)}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
            rows = np.sort(rng.choice(rows, size=n, replace=False))
        out.append(rows)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


class _Tiles(Dataset):
    def __init__(self, index: ShardIndex, rows: np.ndarray):
        self.index = index
        self.rows = rows
        self.reader: TileReader | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        if self.reader is None:
            self.reader = TileReader(self.index, max_open=4)
        r = int(self.rows[i])
        return decode_jpeg(self.reader.read(r)), r


def load_teacher(path: Path, device: torch.device, model: dict | None = None) -> tuple[ViT, dict]:
    """``teacher_*.pt`` から teacher の backbone を作る．``model`` は構成の上書き（例: ``{"readout": "mean"}``）．

    CAPI 型で teacher に predictor を保存したものは，readout を上書きしなければ ``pred`` にする．返す設定は保存した設定の写し．
    readout が ``pred`` なら，保存した predictor を ``pooler`` に付ける（なければ止める）．
    """
    d = torch.load(path, map_location="cpu", weights_only=False)
    cfg = as_current(d["config"])
    over = dict(model or {})
    teacher = d["teacher"]
    pred_state = {k[len("predictor."):]: v for k, v in teacher.items() if k.startswith("predictor.")}
    if cfg["ssl"]["method"] == "ca" and pred_state and "readout" not in over:
        over["readout"] = "pred"  # CAPI は CLS を学習しないので，画像全体の表現は predictor で束ねる
    if over:
        cfg = {**cfg, "model": deep_merge(cfg["model"], over)}
    bb = build_vit(spec_from_dict(cfg["model"]))
    state = {k[len("backbone."):]: v for k, v in teacher.items() if k.startswith("backbone.")}
    bb.load_state_dict(state)
    if bb.spec.readout == "pred":
        if not pred_state:
            raise ValueError(f"readout が pred だが，teacher に predictor が保存されていない: {path}")
        bb.pooler = capi_predictor(bb.spec.width, bb.spec.grid, cfg[cfg["ssl"]["method"]], capi=capi_layout(bb.spec),
                                   spec=bb.spec, rope=bb.rope)
        bb.pooler.load_state_dict(pred_state)
    return bb.to(device).eval(), cfg



@torch.no_grad()
def extract(backbone: torch.nn.Module, indexes: dict[str, ShardIndex], slides: Sequence[int], device: torch.device,
            iters: Sequence[int | None] = (None,), n_per: int = 64, seed: int = 0, batch: int = 256,
            workers: int = 8, routes: bool = True, kind: str = "vit") -> dict:
    """スライドの集合について，倍率ごとに特徴とルーティングを取り出す．

    ``kind`` は ``vit``（本研究の backbone）か外のモデルの種類（``pathssl.eval.encoders.TIMM_KINDS``．``build_backbone`` の
    返すモジュールを渡す）．外のモデルは CLS とパッチの平均だけを出し（readout は cls），反復とルーティングは持たない．
    """
    from pathssl.eval.encoders import TIMM_KINDS, encode

    external = kind in TIMM_KINDS
    if not external and kind != "vit":
        raise ValueError(f"kind は vit か {'，'.join(TIMM_KINDS)}: {kind!r}")
    if external and list(iters) != [None]:
        raise ValueError(f"外のモデル（{kind}）は反復の回数を持たない: iters={list(iters)}")
    moe = backbone.moe_layers() if routes and not external else []
    skip = backbone.spec.n_prefix if moe else 0
    e = backbone.spec.moe.n_experts if moe else 0
    slide_pos = {int(s): i for i, s in enumerate(slides)}
    kinds = ("cls", "patch") if external else feature_kinds(backbone)
    readout = "cls" if external else readout_of(backbone)
    out: dict = {"slides": np.asarray(slides), "iters": list(iters), "readout": readout, "tiles": {},
                 "routes": {}, **{FEATURE_KEYS[k][1]: {} for k in kinds}}
    for mi, m in enumerate(MAGCODES):
        idx = indexes[m]
        rows = pick_tiles(idx, slides, n_per, seed)
        if len(rows) == 0:
            continue
        loader = DataLoader(_Tiles(idx, rows), batch_size=batch, num_workers=workers, pin_memory=True)
        tile_slide = idx.slide[rows]
        feats = {k: {r: [] for r in iters} for k in kinds}
        counts: dict[tuple, torch.Tensor] = {}
        pos = torch.from_numpy(np.array([slide_pos[int(s)] for s in tile_slide])).to(device)
        done = 0
        for img, _ in loader:
            x = center_crop(img.to(device, non_blocking=True))
            nb = x.shape[0]
            for r in iters:
                rec_routes = bool(moe) and r == iters[0]
                if moe:
                    backbone.set_route_recording(rec_routes, keep_topi=rec_routes)
                o = encode(backbone, x, kind=kind) if external else encode(backbone, x, iters=r)
                for k, f in token_features(o, kinds).items():
                    feats[k][r].append(f.half().cpu())
                if rec_routes:
                    p = pos[done:done + nb]
                    for block, got in backbone.route_records():
                        for rec in got:
                            topi = rec.topi[:, skip:]
                            rows_ = rec.rows if rec.rows is not None else torch.arange(topi.shape[0], device=device)
                            sp = p[rows_]
                            key = (block, rec.iteration)
                            if key not in counts:
                                counts[key] = torch.zeros(len(slides), e, dtype=torch.long, device=device)
                            flat = (sp.view(-1, 1, 1) * e + topi).reshape(-1)
                            counts[key].view(-1).index_add_(0, flat, torch.ones_like(flat))
                    backbone.set_route_recording(False)
            done += nb
        name = m
        out["tiles"][name] = {"slide": tile_slide, "row": rows}
        pidx = pos.cpu()
        for k in kinds:
            tile_key, mean_key = FEATURE_KEYS[k]
            out["tiles"][name][tile_key] = {r: torch.cat(v) for r, v in feats[k].items()}
            mean = {}
            for r, f in out["tiles"][name][tile_key].items():
                acc = torch.zeros(len(slides), f.shape[1])
                n = torch.zeros(len(slides))
                acc.index_add_(0, pidx, f.float())
                n.index_add_(0, pidx, torch.ones(len(pidx)))
                mean[r] = (acc / n.clamp_min(1).view(-1, 1), n)
            out[mean_key][name] = mean
        out["routes"][name] = {k: v.cpu().numpy() for k, v in counts.items()}
    return out
