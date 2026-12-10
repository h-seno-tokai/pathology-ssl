"""正則化のプラグイン: 手法の損失に足す項（名前で登録．設定の今のキーから作る）．手法がどの特徴を渡すかを決め，
正則化は重みの予定と損失を持つ．

- ``sac``: SACReg（``reg.sac.*``）．
- ``gram``: Gram anchoring（``reg.gram.*``）．
- ``moe_aux``: MoE の負荷の補助の損失と偏りの更新（``reg.moe_aux.weight``，``model.moe.balance``）．
- ``vicreg``: VICReg（I-JEPA の ``reg.vicreg.var_weight``，``cov_weight``，C-JEPA の ``reg.vicreg.ctx_*_weight``）．
"""

from pathssl.methods.regularizers.gram import GramAnchor, gram_anchor_loss
from pathssl.methods.regularizers.moe_aux import MoEAux, moe_counts, update_moe_bias
from pathssl.methods.regularizers.sac import SACReg
from pathssl.methods.regularizers.vicreg import VICReg

REGULARIZERS = {"sac": SACReg, "gram": GramAnchor, "moe_aux": MoEAux, "vicreg": VICReg}

__all__ = ["REGULARIZERS", "GramAnchor", "MoEAux", "SACReg", "VICReg", "gram_anchor_loss", "moe_counts",
           "update_moe_bias"]


def reg_section(cfg: dict, name: str) -> dict:
    """設定の ``reg.<name>`` の節（無ければ空）．"""
    return (cfg.get("reg") or {}).get(name) or {}
