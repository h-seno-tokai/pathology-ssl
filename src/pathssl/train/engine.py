"""手法を知らない学習のエンジン: 予定，勾配の蓄積と no_sync，勾配の切り詰め，optimizer，EMA，MoE の偏りの更新の呼び出し，
記録の窓，保存と読み込み，途中の評価の呼び出し，compile とデータ並列．

手法（``pathssl.methods``）は ``pathssl.methods.base.Method`` の口でだけエンジンとやり取りする．1 回の更新の流れ:

1. 予定（学習率，weight decay，EMA の係数，teacher の温度）をこの更新の値にし，勾配を 0 にする．
2. 手法の ``steps``: 勾配を蓄積する回ごとの forward と backward（データ並列では最後の回でだけ勾配を同期する）．
3. 手法の ``sync_grads``（データ並列の外の部品の勾配の平均），群ごとの勾配のノルム，student の勾配の切り詰め，
   手法の ``after_clip``（凍結など），optimizer．
4. EMA（手法が返した組），MoE の偏りの更新，手法の ``after_ema``（centering など）．記録（手法の ``record``．main だけ）．

学習率・weight decay・EMA の係数・teacher の温度はステップごとに決める（``Schedules``）．記録（``Recorder``），
途中の評価（``pathssl.eval.callback.TrainingEval``．エンジンは呼ぶだけ），重みの保存は，指定したサンプル数ごとに行う．
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor, nn

from pathssl.backbone import spec_from_dict
from pathssl.masking import check_masks, make_masks
from pathssl.methods.common import _seed
from pathssl.methods.registry import method_class
from pathssl.methods.regularizers.moe_aux import MoEAux
from pathssl.train.augment import AugmentSpec
from pathssl.train.ckpt import Offloader, free_gb, list_fulls, plan_fulls
from pathssl.train.config import optional_path, require_paths
from pathssl.train.schema import as_current
from pathssl.train.data import MAG_NAMES, MAGCODES, TrainStream, build_shard_index, load_slide_table, read_reserved
from pathssl.eval.callback import TrainingEval
from pathssl.provenance import code_state  # noqa: F401（試験と道具の import の道）
from pathssl.train.records import Recorder, normalized_mi

NO_DECAY_NAMES = ("pos_embed", "cls_token", "register_tokens", "mask_token", "centroids")


def cosine(step: int, total: int, start: float, end: float) -> float:
    t = min(max(step / max(total, 1), 0.0), 1.0)
    return end + 0.5 * (start - end) * (1 + math.cos(math.pi * t))


def linear(step: int, total: int, start: float, end: float) -> float:
    t = min(max(step / max(total, 1), 0.0), 1.0)
    return start + (end - start) * t


SHAPES = {"cosine": cosine, "linear": linear}


def local_batch_sizes(batch: int, world: int, accum: int, workers_total: int | None) -> list[int]:
    """全 GPU の 1 回の forward の枚数（``Engine`` の local_sizes）．workers_total を与えたら GPU ごとのワーカーの数に比例
    （割り切れなければ止まる），与えなければ等分し余りを番号の若い GPU に 1 枚ずつ．"""
    if workers_total is not None:
        nws = worker_split(int(workers_total), world)
        if any(batch * n % (int(workers_total) * accum) for n in nws):
            raise ValueError(f"バッチ {batch} を GPU ごとのワーカーの数 {nws} に比例して分けられない"
                             f"（data.workers_total × 蓄積の回数で割り切れない）")
        return [batch * n // (int(workers_total) * accum) for n in nws]
    base, extra = divmod(batch, world * accum)
    return [base + int(r < extra) for r in range(world)]


def worker_split(total: int, world: int) -> list[int]:
    """data.workers_total の GPU ごとの分け方（番号の若い GPU に 1 つずつ多く．例: 8 を 3 GPU で 3・3・2）．"""
    if total < world:
        raise ValueError(f"data.workers_total（{total}）が GPU の数（{world}）より少ない")
    q, r = divmod(total, world)
    return [q + int(i < r) for i in range(world)]


def own_worker_ids(rank: int, nw: int, wbase: int | None) -> set[int]:
    """GPU（rank）の読み出しのワーカーの通し番号（``TrainStream`` と同じ決め方）．wbase が None なら GPU ごとに nw 個
    （ワーカーが 0 なら主のプロセスが 1 つ）．"""
    if wbase is None:
        n = max(nw, 1)
        return set(range(rank * n, rank * n + n))
    return set(range(wbase, wbase + nw))


@dataclass
class Schedules:
    total: int
    lr: float
    min_lr: float
    warmup: int
    wd: tuple[float, float]
    ema: tuple[float, float]
    temp: tuple[float, float]
    temp_warmup: int
    freeze_last: int
    warmup_start: float = 0.0  # warmup の始めの学習率（最大値に対する比）
    wd_shape: str = "cosine"   # weight decay の上げ方（cosine か linear）
    # EMA の係数の上げ方（cosine か linear．lr なら (1 − ema_lr_scale × 学習率)^ema_lr_power で ema の値は使わない．
    # 倍率と指数が 1 なら 1 − 学習率で CAPI と同じ）
    ema_shape: str = "cosine"
    lr_truncate: float = 1.0  # warmup の後の cosine をこの割合で切る（CAPI の truncate_cos．1 なら min_lr まで下げる）
    ema_lr_scale: float = 1.0
    ema_lr_power: float = 1.0
    # 途中からの冷却（WSD の decay の段と同じ）: cooldown_start の更新から cooldown_steps 回で，その時点の学習率から 0 へ直線で下げる．
    # cooldown_ema が hold なら EMA の係数を冷却を始めた時点の値に留める（lr なら予定どおり学習率から決める．ema_shape が lr のとき，
    # 学習率が 0 に近づくと係数が 1 に近づき teacher が止まる）．weight decay と teacher の温度は元の予定のまま
    cooldown_start: int | None = None
    cooldown_steps: int = 0
    cooldown_ema: str = "hold"

    def __post_init__(self) -> None:
        if self.wd_shape not in SHAPES:
            raise ValueError(f"weight decay の予定の形は {sorted(SHAPES)} のどれか: {self.wd_shape!r}")
        if self.ema_shape not in (*SHAPES, "lr"):
            raise ValueError(f"EMA の係数の予定の形は {sorted(SHAPES) + ['lr']} のどれか: {self.ema_shape!r}")
        if not 0 < self.lr_truncate <= 1:
            raise ValueError(f"学習率の cosine を切る割合は 0 より大きく 1 以下: {self.lr_truncate!r}")
        if self.ema_shape == "lr" and not self.ema_lr_scale * self.lr < 1:
            raise ValueError(f"ema_lr_scale × 学習率（{self.ema_lr_scale * self.lr}）は 1 未満")
        if self.cooldown_start is not None:
            if self.cooldown_start < 0 or self.cooldown_steps <= 0:
                raise ValueError(f"冷却は cooldown_start ≥ 0 と cooldown_steps > 0: {self.cooldown_start}, {self.cooldown_steps}")
            if self.cooldown_ema not in ("hold", "lr"):
                raise ValueError(f"cooldown_ema は hold か lr: {self.cooldown_ema!r}")

    def at(self, step: int) -> dict[str, float]:
        v = self._at(step)
        if self.cooldown_start is None or step < self.cooldown_start:
            return v
        c = self._at(self.cooldown_start)
        f = min((step - self.cooldown_start) / self.cooldown_steps, 1.0)
        v["lr"] = c["lr"] * (1.0 - f)
        v["ema"] = c["ema"] if self.cooldown_ema == "hold" else self._ema(step, v["lr"])
        return v

    def _ema(self, step: int, lr: float) -> float:
        if self.ema_shape != "lr":
            return SHAPES[self.ema_shape](step, self.total, *self.ema)
        if self.ema_lr_scale == 1.0 and self.ema_lr_power == 1.0:
            return 1.0 - lr
        return (1.0 - self.ema_lr_scale * lr) ** self.ema_lr_power

    def _at(self, step: int) -> dict[str, float]:
        if step < self.warmup:
            f = step / max(self.warmup, 1)
            lr = self.lr * (self.warmup_start + (1 - self.warmup_start) * f)
        elif self.lr_truncate == 1.0:
            lr = cosine(step - self.warmup, self.total - self.warmup, self.lr, self.min_lr)
        else:
            # cosine の予定の最初の lr_truncate の部分を，warmup の後の全ステップに引き伸ばす（最後は min_lr まで下がらない）
            t = min(max((step - self.warmup) / max(self.total - self.warmup, 1), 0.0), 1.0)
            lr = self.min_lr + 0.5 * (self.lr - self.min_lr) * (1 + math.cos(math.pi * self.lr_truncate * t))
        temp = self.temp[1]
        if step < self.temp_warmup:
            temp = self.temp[0] + (self.temp[1] - self.temp[0]) * step / max(self.temp_warmup, 1)
        ema = self._ema(step, lr)
        return {"lr": lr, "wd": SHAPES[self.wd_shape](step, self.total, *self.wd), "ema": ema, "temp": temp}


def warmup_then_cosine(base: float, final: float, total: int, warmup: int = 0, start: float = 0.0,
                       truncate: float = 1.0) -> np.ndarray:
    """CAPI の公開コードの ``WarmupThenCosine``（``utils.py``）と同じ式の予定（長さ total の配列．同じ numpy の計算）:
    warmup の間は ``linspace(start, base, warmup)``（i / (warmup − 1)．warmup − 1 回目に base に達する），その後は
    final + (base − final)(1 + cos(π · truncate · i / (total − warmup))) / 2．"""
    warm = np.linspace(start, base, warmup)
    iters = np.arange(total - warmup)
    rest = final + 0.5 * (base - final) * (1 + np.cos(np.pi * truncate * iters / len(iters)))
    out = np.concatenate((np.zeros(0), warm, rest))
    if len(out) != total:
        raise ValueError(f"予定の長さ {len(out)} が更新の総数 {total} と違う")
    return out


@dataclass
class CapiSchedules(Schedules):
    """``optim.schedule: capi``: 学習率と EMA の係数を CAPI の公開コードの ``WarmupThenCosine`` の式にする（Python の float で
    ビット単位で同じ）．学習率は base = lr，final = min_lr，始めの値 = warmup_start × lr，truncate = lr_truncate．
    EMA は ema_shape が lr なら学習率から（``Schedules`` と同じ式），cosine なら base = ema[0]，final = ema[1]，
    始めの値 = ema_warmup_start（公開コードの momentum_schedule の形）．総数の後の値は final．weight decay，teacher の温度，
    冷却は ``Schedules`` と同じ．"""
    ema_warmup_start: float = 1.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.ema_shape not in ("cosine", "lr"):
            raise ValueError(f"optim.schedule が capi なら EMA の予定の形は cosine か lr: {self.ema_shape!r}")
        if self.total > 0 and not 0 <= self.warmup <= self.total:
            raise ValueError(f"warmup（{self.warmup}）は 0 以上 総数（{self.total}）以下")
        self._lr = warmup_then_cosine(self.lr, self.min_lr, self.total, self.warmup, self.warmup_start * self.lr,
                                      self.lr_truncate)
        self._mom = None
        if self.ema_shape == "cosine":
            self._mom = warmup_then_cosine(self.ema[0], self.ema[1], self.total, self.warmup, self.ema_warmup_start,
                                           self.lr_truncate)

    def _lr_at(self, step: int) -> float:
        return float(self.min_lr if step >= self.total else self._lr[step])

    def _ema(self, step: int, lr: float) -> float:
        if self._mom is None:
            return super()._ema(step, lr)
        return float(self.ema[1] if step >= self.total else self._mom[step])

    def _at(self, step: int) -> dict[str, float]:
        v = super()._at(step)
        v["lr"] = self._lr_at(step)
        v["ema"] = self._ema(step, v["lr"])
        return v


SCHEDULES = {"default": Schedules, "capi": CapiSchedules}


def is_router_param(name: str) -> bool:
    """MoE の router のパラメータか（線形の router の重みと，cosine router の射影・埋め込み・温度）．"""
    return any(part.startswith("router") for part in name.split("."))


WD_RULES = ("default", "capi")


def optimizer_groups(named: list[tuple[str, nn.Parameter]], optim_cfg: dict, lr_scales: dict[str, float] | None = None,
                     wd_scales: dict[str, float] | None = None, layer_scale=None
                     ) -> tuple[list[dict], list[str | float], list[float], list[float]]:
    """AdamW のパラメータの群と，群ごとの weight decay の扱い，学習率の倍率，weight decay の倍率を返す．

    weight decay をかけるパラメータは ``optim.wd_rule`` で決める．
    - "default": 1 次元以下のもの（bias，正規化の層）と ``NO_DECAY_NAMES`` の名前のものにはかけない．
    - "capi"（CAPI の公開コードの ``get_params_groups``）: 名前が ".bias" で終わるものにはかけず，正規化の層の重み
      （名前に "norm" と "weight" を含む）は ``optim.norm_wd_scale`` 倍にする．register と隠し用のトークンにはかける．
      LayerScale の係数（".gamma"．CAPI の backbone は持たない）にもかけない．
      学習する位置埋め込み（CAPI は RoPE で対応する物がない）には，既定の規則と同じくかけない．
      ``wd_scales``（名前の先頭 → 倍率．例: {"clustering.": 0.1}）に当たるものは，bias も含めてその倍率でかける．
    群の順は (weight decay を予定に従わせる，0) の 2 つが先で，既定の設定ではこの 2 つだけ（今までの optimizer と同じ形）．
    ``optim.router_weight_decay`` に値を与えると，router のパラメータをその固定の値の群に分ける．
    ``lr_scales`` は名前の先頭 → 学習率の倍率（例: {"backbone.patch_embed.": 0.2}）．
    ``layer_scale`` は名前 → 学習率の倍率の関数（層ごとの減衰．``lr_scales`` の倍率に掛ける）．
    """
    rule = str(optim_cfg.get("wd_rule") or "default")
    if rule not in WD_RULES:
        raise ValueError(f"optim.wd_rule は {' か '.join(WD_RULES)}: {rule!r}")
    if rule == "default" and wd_scales:
        raise ValueError("weight decay の倍率（wd_scales）は optim.wd_rule が capi のときだけ")
    norm_scale = optim_cfg.get("norm_wd_scale")
    if rule == "capi" and norm_scale is None:
        raise ValueError("optim.wd_rule が capi なら optim.norm_wd_scale を与える")
    router_wd = optim_cfg.get("router_weight_decay")
    lr_scales = lr_scales or {}
    wd_scales = wd_scales or {}
    buckets: dict[tuple, list[nn.Parameter]] = {}
    for name, p in named:
        if not p.requires_grad:
            continue
        wd_scale = 1.0
        if rule == "default":
            decay = not (p.ndim <= 1 or name.split(".")[-1] in NO_DECAY_NAMES)
        else:
            pre = next((s for pre, s in wd_scales.items() if name.startswith(pre)), None)
            if pre is not None:
                decay, wd_scale = True, float(pre)
            elif name.endswith((".bias", ".gamma")) or name.split(".")[-1] == "pos_embed":
                decay = False
            else:
                decay = True
                if "norm" in name and "weight" in name:
                    wd_scale = float(norm_scale)
        mode: str | float = "sched" if decay else "zero"
        if not decay:
            wd_scale = 0.0
        if router_wd is not None and is_router_param(name):
            mode, wd_scale = float(router_wd), 1.0
        scale = next((s for pre, s in lr_scales.items() if name.startswith(pre)), 1.0)
        if layer_scale is not None:
            scale *= layer_scale(name)
        buckets.setdefault((mode, float(scale), wd_scale), []).append(p)
    keys = sorted(buckets, key=lambda k: (k[0] != "sched", k[0] != "zero", str(k[0]), k[1], -k[2]))
    groups = [{"params": buckets[k], "weight_decay": 0.0} for k in keys]
    return groups, [k[0] for k in keys], [k[1] for k in keys], [k[2] for k in keys]


def clip_or_norm(params: list[nn.Parameter], clip: float | None) -> Tensor:
    """勾配の全体のノルム．clip が None でなければ，そのノルムで切り詰める（``clip_grad_norm_``）．"""
    if clip is not None:
        return torch.nn.utils.clip_grad_norm_(params, clip)
    grads = [p.grad for p in params if p.grad is not None]
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))




class Engine:
    """手法を知らない学習のエンジン．手法は設定から ``pathssl.methods.registry`` で選ぶ（``method`` で与えてもよい）．
    手法の状態は ``algo`` から読む．"""

    def __init__(self, cfg: dict, run_dir: Path, device: torch.device, rank: int = 0, world: int = 1, method=None):
        cfg = as_current(cfg)
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.device = device
        self.rank, self.world = rank, world
        self.main = rank == 0
        self.seed = int(cfg["seed"])
        # モデルの初期値は全 GPU で同じにする（データ並列は student しか写さないので，teacher やクラスタの重心が GPU ごとに
        # 違う値で始まらないように）．その後の乱数は GPU ごとに変える．rank 0 の乱数の流れは今までと同じ
        torch.manual_seed(_seed(self.seed, 0, 0))
        np.random.seed(_seed(self.seed, rank, 1) % (2 ** 32))

        s, o = cfg["ssl"], cfg["optim"]
        algo_cls = method if method is not None else method_class(cfg)
        # batch は 1 回の更新の全体のバッチ（全 GPU と，勾配を蓄積する回の合計）．local_batch は 1 回の forward の GPU ごとの枚数
        self.batch = int(o["batch_size"])
        self.accum = int(o.get("accum_steps") or 1)
        if self.accum > 1 and not algo_cls.supports_accum:
            raise ValueError(f"{algo_cls.__name__} は勾配の蓄積（optim.accum_steps > 1）に対応していない")
        if self.accum < 1:
            raise ValueError("勾配を蓄積する回数は 1 以上")
        if self.batch < world:
            raise ValueError("バッチが GPU の数より少ない")
        # 全 GPU の 1 回の forward の枚数．data.workers_total を与えたときは，GPU ごとのワーカーの数に比例させる（どのワーカーも
        # 1 回の更新で同じ枚数を出し，シャードを同じ速さで読む．例: 256 をワーカー 3・3・2 の 3 GPU で 96・96・64）．
        # 与えないときは等分し，割り切れなければ番号の若い GPU に 1 枚ずつ多く配る（例: 256 を 3 GPU で 86・85・85）
        self.local_sizes = local_batch_sizes(self.batch, world, self.accum, (cfg.get("data") or {}).get("workers_total"))
        if len(set(self.local_sizes)) > 1 and not (algo_cls.supports_uneven and self.accum == 1):
            raise ValueError(f"GPU ごとの枚数が揃わない（{self.local_sizes}）: バッチが GPU の数と勾配を蓄積する回数の積で"
                             f"割り切れないか，data.workers_total が GPU の数で割り切れない")
        self.local_batch = self.local_sizes[rank]
        # loss_scale は手法が損失にかける倍率で，データ並列の勾配の平均（GPU の数で割る）を全体の画像の平均にする（揃えば 1）
        self.loss_scale = self.local_batch * world * self.accum / self.batch
        clip = o.get("clip_grad")
        self.clip = None if clip is None else float(clip)  # 勾配の切り詰め（null なら切り詰めない）
        self.spec = spec_from_dict(cfg["model"])
        self.algo = algo_cls(self)
        self.method = getattr(self.algo, "ssl_method", "dino")  # 手法の系統（dino，capi，ijepa）
        self.algo.check_spec(self.spec)
        self._build()
        if rank:
            torch.manual_seed(_seed(self.seed, rank, 0))
        self.moe_aux = MoEAux(self.student.backbone, self.teacher.backbone, cfg)
        self.moe = self.moe_aux.layers
        self.moe_teacher = self.moe_aux.teacher_blocks
        self.check_masks()

        total = math.ceil(int(o["total_samples"]) / self.batch)
        # 学習率は lr_scaling_base 枚あたりの値をバッチに比例させる．lr_scaling_base が null なら比例させない（lr をそのまま使う）
        base = o.get("lr_scaling_base")
        lr = float(o["lr"]) * (self.batch / float(base) if base is not None else 1.0)
        kind = str(o.get("schedule") or "default")
        if kind not in SCHEDULES:
            raise ValueError(f"optim.schedule は {' か '.join(SCHEDULES)}: {kind!r}")
        extra = {"ema_warmup_start": float(o.get("ema_warmup_start", 1.0))} if kind == "capi" else {}
        self.sched = SCHEDULES[kind](
            total=total, lr=lr, min_lr=float(o["min_lr"]), warmup=round(total * float(o["warmup"])),
            wd=tuple(o["weight_decay"]), ema=tuple(o["ema"]), temp=tuple(s["teacher_temp"]),
            temp_warmup=round(total * float(s["teacher_temp_warmup"])), freeze_last=round(total * float(o["freeze_last_layer"])),
            warmup_start=float(o.get("warmup_start") or 0.0), wd_shape=str(o.get("wd_schedule") or "cosine"),
            ema_shape=str(o.get("ema_schedule") or "cosine"), lr_truncate=float(o.get("lr_truncate_cos") or 1.0),
            ema_lr_scale=float(o.get("ema_lr_scale") or 1.0), ema_lr_power=float(o.get("ema_lr_power") or 1.0),
            cooldown_start=None if o.get("cooldown_start") is None else round(int(o["cooldown_start"]) / self.batch),
            cooldown_steps=round(int(o.get("cooldown_samples") or 0) / self.batch),
            cooldown_ema=str(o.get("cooldown_ema") or "hold"), **extra)
        self.aug = replace(AugmentSpec(), **{k: tuple(v) if isinstance(v, list) else v
                                             for k, v in (cfg.get("augment") or {}).items()})

        lg = cfg["log"]
        self.scalar_every = int(lg["scalar_every"])
        self.window = int(lg["window"])
        self.probe_every = max(1, round(int(lg["probe_every"]) / self.batch))
        self.probe_iters_every = max(1, round(int(lg["probe_iters_every"]) / self.batch))
        extra_every = lg.get("probe_extra_every") or lg["probe_every"]
        self.probe_extra_every = max(1, round(int(extra_every) / self.batch))
        self.ckpt_every = max(1, round(int(lg["ckpt_every"]) / self.batch))
        self.keep_full = int(lg["keep_full"])
        every = lg.get("keep_full_every")
        self.keep_full_every = None if every is None else int(every)  # サンプル．k·keep_full_every を初めて超えた full を残す
        te = lg.get("teacher_every")
        self.teacher_every = None if te is None else int(te)  # サンプル．null なら teacher も full と同じ ckpt_every ごと
        # 空きが offload_min_free_gb を下回ったら，残す full のうち新しい keep_full 個より古いものを offload_dir へ逃がす（main だけ）
        self.offload_min_free_gb = float(lg.get("offload_min_free_gb") or 0.0)
        self.offloader: Offloader | None = None
        # 逃がす先: log.offload_dir があればその場所，なければ log.offload のとき paths.offload（実行環境の場所）
        dest = lg.get("offload_dir") or ((cfg.get("paths") or {}).get("offload") if lg.get("offload") else None)
        if self.main and lg.get("offload") and not dest:
            print("log.offload だが paths.offload がない: 古い full を逃がさない", flush=True)
        if self.main and dest:
            self.offloader = Offloader(Path(dest).expanduser() / self.run_dir.name / "ckpt")
        self.rec = Recorder(self.run_dir, self.scalar_every, self.window, enabled=self.main)
        self.step = 0
        self.worker_states: dict[int, dict] = {}
        self.own_workers: set[int] | None = None  # この GPU のワーカーの通し番号（setup_data が決める）
        self.evaluator = TrainingEval(self)  # 学習中の評価（pathssl.eval.callback）
        self._lookups: dict[str, Tensor] = {}
        self.n_groups: dict[str, int] = {}
        # エンジンと手法の属性の名前は重ねない（手法の状態は algo からだけ読む）
        both = (set(vars(self)) | set(dir(type(self)))) & (set(vars(self.algo)) - {"engine"})
        if both:
            raise TypeError(f"エンジンと手法の属性の名前が重なる: {sorted(both)}")

    # ------------------------------------------------------------------ 準備

    def _build(self) -> None:
        """手法の部品を作り，compile，データ並列，optimizer，EMA の組，記録の群を用意する．"""
        built = self.algo.build()
        self.teacher = built.teacher
        self._compile(built.compile)
        self._wrap(built.student)
        self._make_optimizer(built.named, built.lr_scales, built.wd_scales, built.layer_scale)
        self.s_params = list(built.s_params)
        self.t_params = list(built.t_params)
        self.groups = self._param_groups(built.student, self.algo.param_group_prefixes)
        self.groups.update(built.extra_groups)
        self.algo.after_build()

    def _compile(self, modules: list[nn.Module]) -> None:
        if not self.cfg["optim"].get("compile"):
            return
        # ブロックごとに torch.compile する（画像の枚数は変わるので dynamic）．MoE の記録の部分は Python のまま動く．
        # 全ブロックが同じ forward のコードを共有し，FFN の種類・勾配の有無・再計算の有無の組み合わせごとに
        # コンパイルが要るので，やり直しの上限を上げる
        import torch._dynamo.config as dcfg

        for name, value in (("recompile_limit", 64), ("cache_size_limit", 64), ("accumulated_recompile_limit", 1024),
                            ("accumulated_cache_size_limit", 1024)):
            if hasattr(dcfg, name):
                setattr(dcfg, name, value)
        # データ並列では，dynamo がグラフを通信のバケツの区切りで分ける（DDPOptimizer）が，ブロックごとに
        # コンパイルするので要らず，MoE のブロックの動的な形では失敗する
        dcfg.optimize_ddp = False
        for m in modules:
            if not hasattr(m, "blocks"):
                continue
            for blk in m.blocks:
                blk.compile(dynamic=True)

    def _wrap(self, student: nn.Module) -> None:
        self.student = student
        self.model = student
        if self.world > 1:
            self.model = self._ddp(student, find_unused=self.algo.ddp_find_unused)

    def _ddp(self, module: nn.Module, find_unused: bool = False) -> nn.Module:
        """データ並列で包む．勾配は通信のバケツをそのまま使い（勾配の写しを持たない），
        ``optim.ddp_bf16_grads`` なら通信する勾配を bfloat16 に縮める（GPU の間の帯域が狭いとき）．"""
        device_ids = None if self.device.type == "cpu" else [self.device.index]  # CPU（gloo）では装置を与えない
        ddp = nn.parallel.DistributedDataParallel(module, device_ids=device_ids, find_unused_parameters=find_unused,
                                                  gradient_as_bucket_view=True)
        if self.cfg["optim"].get("ddp_bf16_grads"):
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

            ddp.register_comm_hook(None, default_hooks.bf16_compress_hook)
        return ddp

    def no_sync(self, i: int, n: int):
        """勾配を蓄積する n 回のうち i 回目の forward と backward の文脈（データ並列では最後の回でだけ勾配を同期する）．"""
        sync = i == n - 1 or self.world == 1
        return contextlib.nullcontext() if sync else self.model.no_sync()

    def _make_optimizer(self, named: list[tuple[str, nn.Parameter]], lr_scales: dict[str, float] | None = None,
                        wd_scales: dict[str, float] | None = None, layer_scale=None) -> None:
        o = self.cfg["optim"]
        groups, self.wd_modes, self.lr_scales, self.wd_scales = optimizer_groups(named, o, lr_scales, wd_scales,
                                                                                 layer_scale)
        self.opt = torch.optim.AdamW(groups, lr=0.0, betas=tuple(o["betas"]), eps=float(o["eps"]))

    def sched_record(self, sc: dict[str, float]) -> dict[str, float]:
        """記録する予定の値（``log.sched_record``）．used: weight decay は fixed_weight_decay があればその値，温度は手法の
        teacher の温度（``Method.used_temp``．使わない手法は記録しない）．all: 予定の表のすべて．"""
        if (self.cfg["log"].get("sched_record") or "used") == "all":
            return sc
        out = dict(sc)
        fixed = self.cfg["optim"].get("fixed_weight_decay")
        if fixed is not None:
            out["wd"] = float(fixed)
        temp = self.algo.used_temp(sc)
        if temp is None:
            out.pop("temp", None)
        else:
            out["temp"] = temp
        return out

    def _set_hparams(self, sc: dict[str, float]) -> None:
        """このステップの学習率と weight decay を群ごとに設定する．"""
        fixed = self.cfg["optim"].get("fixed_weight_decay")
        for g, mode, scale, wd_scale in zip(self.opt.param_groups, self.wd_modes, self.lr_scales, self.wd_scales):
            g["lr"] = sc["lr"] * scale
            if mode == "sched":
                wd = sc["wd"] if fixed is None else float(fixed)
                g["weight_decay"] = wd if wd_scale == 1.0 else wd * wd_scale
            elif mode == "zero":
                g["weight_decay"] = 0.0
            else:
                g["weight_decay"] = float(mode)

    @staticmethod
    def _param_groups(student: nn.Module, prefixes) -> dict[str, list[nn.Parameter]]:
        """記録の群（勾配と重みのノルム）．prefixes は手法の (ヘッドの名前の先頭，predictor の名前の先頭)．"""
        heads, predictor = prefixes
        g: dict[str, list[nn.Parameter]] = {"patch_embed": [], "attn": [], "ffn": [], "experts": [], "router": [],
                                            "shared_expert": [], "recurrent": [], "heads": [], "predictor": [],
                                            "other": []}
        for name, p in student.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith(heads):
                key = "heads"
            elif name.startswith(predictor):
                key = "predictor"
            elif "patch_embed" in name:
                key = "patch_embed"
            elif ".attn." in name:
                key = "attn"
            elif is_router_param(name):
                key = "router"
            elif ".shared_fc" in name:
                key = "shared_expert"
            elif name.endswith((".w1", ".w2")):
                key = "experts"
            elif ".ffn." in name:
                key = "ffn"
            elif "adapter" in name or "state_norm" in name:
                key = "recurrent"
            else:
                key = "other"
            g[key].append(p)
        return {k: v for k, v in g.items() if v}

    def write_run_info(self, loaded_cfg: dict | None = None) -> None:
        """再現のための記録: コードのコミットと作業ツリーの状態（``code_state``），パッケージの版，計算機と GPU の名前，
        乱数の種，読み込んだ設定（``loaded_cfg``）と既定値で埋めた設定（``self.cfg``）．"""
        import os
        import platform
        import subprocess
        import sys

        # コードの場所: 読み込んだ pathssl の場所の git の作業ツリー（入れた写しなら，今の作業の場所）
        code = Path(__file__).resolve().parents[2]
        state = code_state(code)
        if state["repo"] is None:
            state = code_state(Path.cwd())
        repo = state.pop("repo")
        info = {
            **state, "code": str(code), "code_in_repo": repo is not None and code.is_relative_to(repo),
            "host": platform.node(), "python": sys.version.split()[0], "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "world": self.world, "seed": self.seed, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cwd": os.getcwd(), "method_facts": self.algo.run_facts(), "config": loaded_cfg, "config_current": self.cfg,
        }
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str),
                                                    encoding="utf-8")
        try:
            freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True,
                                    timeout=60).stdout
        except Exception:  # noqa: BLE001
            freeze = ""
        (self.run_dir / "packages.txt").write_text(freeze.strip() + "\n", encoding="utf-8")

    # ------------------------------------------------------------------ データ

    @property
    def mask_needs(self) -> tuple[str, ...]:
        return self.algo.mask_needs

    def mask_kind(self) -> tuple[str, dict]:
        """読み出しのワーカーが作る隠し方の名前と引数（手法が宣言する）．"""
        return self.algo.mask_kind()

    def check_masks(self) -> None:
        """隠し方の名前と引数が登録の表に合い，返すキーが手法の要るキーを含むことを確かめる（合わなければ止める）．"""
        kind, kw = self.mask_kind()
        check_masks(kind, kw, self.mask_needs)
        check = getattr(self.algo, "check_query_count", None)  # JEPA の系統: query.base が total なら予測の数が隠した数以下か
        if check is not None:
            check()

    def synthetic_batch(self, b: int, g: torch.Generator, rng: np.random.Generator) -> dict:
        """合成のバッチ（``pathssl-train check`` の速さとメモリの確認用）．隠し方は読み出しのワーカーと同じ登録の表を通す．"""
        kind, kw = self.mask_kind()
        out = {"img": torch.randint(0, 256, (b, 3, 392, 392), dtype=torch.uint8, generator=g),
               "mag": torch.zeros(b, dtype=torch.long), "slide": torch.zeros(b, dtype=torch.long)}
        out.update(make_masks(kind, kw, rng, b, self.spec.grid))
        return out

    def setup_data(self, start_states: dict | None = None) -> None:
        paths = require_paths(self.cfg, "data_root")
        slides = load_slide_table(paths["data_root"])
        reserved = read_reserved(optional_path(self.cfg, "reserved"))  # null なら予約なし
        exclude = np.zeros(len(slides), dtype=bool)
        exclude[[slides.index[s] for s in reserved if s in slides.index]] = True
        exclude |= slides.split == 1  # 念のため（ホールドアウトは事前学習のシャードにない）
        idx = [build_shard_index(paths["data_root"], "pretrain", m, slides) for m in MAGCODES]
        d = self.cfg["data"]
        kind, kw = self.mask_kind()
        total = d.get("workers_total")
        if total is None:
            nw, wbase = int(d["workers"]), None
        else:
            nws = worker_split(int(total), self.world)
            nw, wbase = nws[self.rank], sum(nws[:self.rank])
        self.own_workers = own_worker_ids(self.rank, nw, wbase)
        self.n_workers_total = int(total) if total is not None else self.world * max(nw, 1)
        if start_states:
            # 保存したときのワーカーの合計と今の合計が合うか（合わないとシャードの割り当てが変わり，ほかのワーカーのシャードの
            # 位置を戻してしまう）．合計を記録していない古いチェックポイントは，通し番号が今の合計に収まるかだけを見る
            saved = getattr(self, "_ckpt_worker_count", None)
            if (saved is not None and saved != self.n_workers_total) or max(start_states) >= self.n_workers_total:
                raise ValueError(f"チェックポイントのワーカーの合計（{saved if saved is not None else '記録なし'}，通し番号の最大 "
                                 f"{max(start_states)}）が今の合計 {self.n_workers_total} と合わない．data.workers（GPU ごと）か "
                                 f"data.workers_total（全体）を保存したときと同じ合計にする")
        stream = TrainStream(idx, d["mag_probs"], exclude, self.local_batch, self.seed, self.rank, self.world,
                             mask_grid=self.spec.grid, start=start_states, mask_kind=kind, mask_args=kw,
                             worker_base=wbase, worker_total=None if total is None else int(total))
        self.loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=nw, pin_memory=True,
                                                  prefetch_factor=int(d["prefetch"]) if nw else None,
                                                  persistent_workers=nw > 0)
        for kind in ("project", "organ", "institution"):
            arr = getattr(slides, kind)
            self._lookups[kind] = torch.from_numpy(arr).to(self.device)
            self.n_groups[kind] = int(arr.max()) + 1
        self.n_groups["mag"] = len(MAGCODES)
        self.slides = slides
        if self.main:
            meta = {k: getattr(slides, f"{k}_names") for k in ("project", "organ", "institution")}
            meta["mag"] = list(MAG_NAMES)
            (self.run_dir / "groups.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
            self.evaluator.setup()

    # ------------------------------------------------------------------ 1 ステップ

    def train_step(self, batches: list[dict]) -> None:
        """1 回の更新．batches は勾配を蓄積する回（``optim.accum_steps``）ごとのバッチ．学習率などの予定，勾配の切り詰め，
        optimizer，EMA，MoE の偏りの値の更新は，1 回の更新ごとに 1 回だけ行う．"""
        step = self.step
        sc = self.sched.at(step)
        self._set_hparams(sc)
        log_now = (step + 1) % self.scalar_every == 0
        n = len(batches)
        if n != self.accum:
            raise ValueError(f"バッチの数 {n} が勾配を蓄積する回数 {self.accum} と合わない")

        self.opt.zero_grad(set_to_none=True)
        caps = self.moe_aux.new_capture()
        micro = self.algo.steps(batches, step, log_now, caps)
        self.moe_aux.restore(caps)  # 偏りの値の更新と負荷の記録は，すべての回の振り分けを数える
        self.algo.sync_grads()

        gnorms = {k: torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in ps if p.grad is not None])))
                  for k, ps in self.groups.items() if any(p.grad is not None for p in ps)}
        total_norm = clip_or_norm(list(self.student.parameters()), self.clip)
        self.algo.after_clip(self.clip, step, log_now)
        self.opt.step()

        with torch.no_grad():
            mom = sc["ema"]
            torch._foreach_mul_(self.t_params, mom)
            torch._foreach_add_(self.t_params, self.s_params, alpha=1 - mom)
        self.moe_aux.update_bias()
        self.algo.after_ema()

        if self.main:
            moe_stats = self.moe_aux.stats() if log_now else []
            self.algo.record(micro, self.sched_record(sc), total_norm, gnorms, moe_stats, log_now)
        self.moe_aux.clear()
        self.step += 1

    # ------------------------------------------------------------------ 記録

    def groups_of(self, batch: dict) -> dict[str, Tensor]:
        slide = batch["slide"].to(self.device, non_blocking=True)
        out = {k: self._lookups[k][slide] for k in ("project", "organ", "institution")}
        out["mag"] = batch["mag"].to(self.device, non_blocking=True)
        return out

    def record_moe(self, moe_stats) -> None:
        self.moe_aux.record(self.rec, moe_stats)

    def record_routes(self, routes, g: dict[str, Tensor], b: int) -> None:
        self.moe_aux.record_routes(self.rec, routes, g, b, self.n_groups, self.device)

    def _flush_window(self, step: int) -> None:
        tabs = self.rec.flush_window(step)
        out = {}
        for k, v in tabs.items():
            if k.startswith("route_"):
                kind, block = k[len("route_"):].split("/")
                out[f"route/{kind}/{block}"] = normalized_mi(v)
            elif k.startswith("loss_") and "_by_" in k:
                kind = k.split("_by_")[1]
                n = np.maximum(tabs[f"n_by_{kind}"], 1)
                if kind == "mag":
                    for i, name in enumerate(MAG_NAMES):
                        out[f"{k.split('_by_')[0].replace('_', '/')}_by_mag/{name}"] = float(v[i] / n[i])
        self.rec.write_scalars(step, out)

    # ------------------------------------------------------------------ 保存と再開

    def _probe_backbone(self):
        """途中の評価に渡す backbone（with で使う．手法が決める）．"""
        return self.algo.probe_backbone()

    def _teacher_state(self) -> dict:
        return self.algo.teacher_state()

    def save(self, kind: str) -> None:
        """``teacher``（評価用）か ``full``（再開用）を保存する．データ並列では全 GPU のワーカーの状態を集める．"""
        states = self.worker_states
        if self.world > 1 and kind != "teacher":
            # 再開すると，どの GPU もチェックポイントの全ワーカーの状態を持つ．自分のワーカーの分だけを送る（ほかの GPU の
            # ワーカーの古い状態で新しい状態を上書きしない）
            if self.own_workers is not None:
                states = {k: v for k, v in states.items() if k in self.own_workers}
            gathered: list = [None] * self.world
            dist.all_gather_object(gathered, states)
            states = {k: v for d in gathered for k, v in d.items()}
        if not self.main:
            return
        samples = self.step * self.batch
        ck = self.run_dir / "ckpt"
        ck.mkdir(parents=True, exist_ok=True)
        data = {"step": self.step, "samples": samples, "config": self.cfg, **self._teacher_state()}
        if kind == "teacher":
            path = ck / f"teacher_{samples:09d}.pt"
        else:
            data.update({"student": self.student.state_dict(), "optimizer": self.opt.state_dict(),
                         "worker_states": states, "worker_count": getattr(self, "n_workers_total", None),
                         "torch_rng": torch.get_rng_state()})
            if self.device.type == "cuda":
                data["cuda_rng"] = torch.cuda.get_rng_state(self.device)
            path = ck / f"full_{samples:09d}.pt"
        tmp = path.with_suffix(".pt.part")
        torch.save(data, tmp)
        os.replace(tmp, path)
        if kind == "full":
            self._prune_fulls(ck)

    def _teacher_due(self, step: int) -> bool:
        """更新 step の後に teacher（評価用）を保存するか．log.teacher_every が null なら full と同じ ckpt_every ごと．
        値を与えると，k·teacher_every サンプル（k ≥ 1）を初めて超えた（または等しい）更新ごと．どちらでも最後の更新では保存する．"""
        if step == self.sched.total:
            return True
        if self.teacher_every is None:
            return step % self.ckpt_every == 0
        s = step * self.batch
        return s // self.teacher_every != (s - self.batch) // self.teacher_every

    def _prune_fulls(self, ck: Path) -> None:
        """古い full を消し，空きが足りなければ再開に要らない古いものを逃がす（pathssl.train.ckpt）．main だけが呼ぶ．"""
        fulls = list_fulls(ck)
        remove, older = plan_fulls(fulls, self.ckpt_every * self.batch, self.keep_full, self.sched.total * self.batch,
                                   self.keep_full_every)
        for s in remove:
            fulls[s].unlink()
        if self.offloader is None or not older:
            return
        free = free_gb(ck)
        if free < self.offload_min_free_gb:
            n = sum(self.offloader.submit(fulls[s]) for s in older)
            if n:
                print(f"{ck} の空き {free:.0f} GB < {self.offload_min_free_gb:.0f} GB: full を {n} 個 "
                      f"{self.offloader.dest} へ逃がす", flush=True)

    def _check_accum(self, d: dict) -> None:
        """再開するチェックポイントと，勾配を蓄積する回数（乱数の種と読み出しの位置が依存する）と，weight decay と EMA の係数の
        予定の形が同じか．"""
        so, o = d["config"]["optim"], self.cfg["optim"]
        saved = int(so.get("accum_steps") or 1)
        if saved != self.accum:
            raise ValueError(f"勾配を蓄積する回数がチェックポイント（{saved}）と違う（{self.accum}）")
        for k in ("wd_schedule", "ema_schedule"):
            a, b = so.get(k) or "cosine", o.get(k) or "cosine"
            if a != b:
                raise ValueError(f"optim.{k} がチェックポイント（{a}）と違う（{b}）")

    def load(self, path: Path) -> dict:
        d = torch.load(path, map_location=self.device, weights_only=False)
        self._check_accum(d)
        self.student.load_state_dict(d["student"])
        self.algo.load_teacher(d)
        self.opt.load_state_dict(d["optimizer"])
        torch.set_rng_state(d["torch_rng"].cpu())
        if self.device.type == "cuda" and d.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(d["cuda_rng"].cpu(), self.device)
        self.step = int(d["step"])
        self.worker_states = d["worker_states"]
        self._ckpt_worker_count = d.get("worker_count")  # 保存したときのワーカーの合計（古いチェックポイントには無い）
        return d["worker_states"]

    # ------------------------------------------------------------------ ループ

    def run(self, max_steps: int | None = None) -> None:
        total = self.sched.total if max_steps is None else min(self.sched.total, self.step + max_steps)
        it = iter(self.loader)
        t_last = time.perf_counter()
        wait = 0.0
        n_since = 0
        while self.step < total:
            t0 = time.perf_counter()
            batches = [next(it) for _ in range(self.accum)]
            wait += time.perf_counter() - t0
            for batch in batches:
                self.worker_states[int(batch["worker"])] = batch["state"]
            self.train_step(batches)
            n_since += 1
            step = self.step
            if self.main and step % self.scalar_every == 0:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                now = time.perf_counter()
                dt = (now - t_last) / n_since
                self.rec.add("speed/step_s", dt)
                self.rec.add("speed/data_wait_s", wait / n_since)
                self.rec.add("speed/img_per_s", self.batch / dt)
                vals = self.rec.flush_scalars(step)
                t_last, wait, n_since = now, 0.0, 0
                if step % (self.scalar_every * 10) == 0:
                    print(f"step {step}/{self.sched.total} loss {vals.get('loss/total', float('nan')):.4f} "
                          f"{vals.get('speed/img_per_s', 0):.1f} img/s", flush=True)
            if self.main and step % self.window == 0:
                self._flush_window(step)
            if self.main and step % (self.window * 10) == 0:
                self.rec.save_history()
            self.evaluator.after_step(step)
            if self._teacher_due(step):
                self.save("teacher")
            if step % self.ckpt_every == 0 or step == self.sched.total:
                self.save("full")
        if self.main:
            self.rec.flush_scalars(self.step)
            self.rec.close()
            if self.offloader is not None:
                self.offloader.close()
