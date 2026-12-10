"""JEPA の系統の学習のエンジン（再輸出と ``JEPATrainer``）．JEPA の系統の手法は ``pathssl.methods``（流れの説明は
``pathssl.methods.jepa_base``）．``JEPATrainer`` は JEPA の系統（CA，I-JEPA）の設定だけを受ける学習のエンジン
``pathssl.train.engine.Engine``（DINO の設定なら止める）．

ここの名前を差し替えても学習には効かない（手法とエンジンは定義したモジュールの名前を読む）．入力の作り方
（``single_view``）は ``pathssl.train.augment`` にあり，手法のモジュール（``pathssl.methods.capi``，``pathssl.methods.ijepa``）が読む．"""

from pathssl.methods.common import _seed
from pathssl.methods.jepa_parts import (CAPI_QUERY, CAPI_REQUIRED, JEPA_METHODS, METHOD_MASKS, JEPANet, TargetNet, _ln,
                                       _rms, capi_n_pred, check_capi_config, layer_decay_fn, load_frozen_backbone,
                                       record_jepa, sk_groups)
from pathssl.methods.registry import method_name
from pathssl.methods.regularizers.gram import gram_anchor_loss
from pathssl.methods.regularizers.moe_aux import update_moe_bias
from pathssl.ssl.predictor import pred_pos_grad_of
from pathssl.train.engine import Engine, clip_or_norm


class JEPATrainer(Engine):
    """JEPA の系統の学習（``Engine`` と同じ．設定の手法が JEPA の系統でなければ止める）．"""

    def __init__(self, cfg: dict, *args, **kwargs):
        name = method_name(cfg)
        if name == "dino":
            raise ValueError("JEPATrainer は JEPA の系統の設定だけ（DINO は pathssl.train.trainer.Trainer）")
        super().__init__(cfg, *args, **kwargs)


__all__ = ["CAPI_QUERY", "CAPI_REQUIRED", "JEPA_METHODS", "METHOD_MASKS", "JEPANet", "JEPATrainer", "TargetNet", "_ln", "_rms",
           "_seed", "capi_n_pred", "check_capi_config", "clip_or_norm", "gram_anchor_loss", "layer_decay_fn",
           "load_frozen_backbone", "pred_pos_grad_of", "record_jepa", "sk_groups", "update_moe_bias"]
