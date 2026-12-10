"""DINO の学習のエンジン（再輸出と ``Trainer``）．学習は ``pathssl.train.engine.Engine``（手法を知らないエンジン）と
``pathssl.methods``（手法）が行う．``Trainer`` は DINO の設定だけを受ける ``Engine``（JEPA の系統の設定なら止める）．

ここの名前を差し替えても学習には効かない（手法とエンジンは定義したモジュールの名前を読む）．"""

from pathssl.methods.common import _rankme, _seed, count
from pathssl.methods.dino import SSLNet
from pathssl.methods.registry import method_name
from pathssl.methods.regularizers.moe_aux import moe_counts, update_moe_bias
from pathssl.train.engine import (NO_DECAY_NAMES, SHAPES, WD_RULES, Engine, Schedules, clip_or_norm, cosine, is_router_param,
                                 linear, optimizer_groups)


class Trainer(Engine):
    """DINO＋iBOT の学習（``Engine`` と同じ．設定の手法が DINO でなければ止める）．"""

    def __init__(self, cfg: dict, *args, **kwargs):
        name = method_name(cfg)
        if name != "dino":
            raise ValueError(f"Trainer は DINO の設定だけ（手法 {name!r}．JEPA の系統は pathssl.train.jepa.JEPATrainer）")
        super().__init__(cfg, *args, **kwargs)


__all__ = ["NO_DECAY_NAMES", "SHAPES", "WD_RULES", "Engine", "SSLNet", "Schedules", "Trainer", "_rankme", "_seed",
           "clip_or_norm", "cosine", "count", "is_router_param", "linear", "moe_counts", "optimizer_groups",
           "update_moe_bias"]
