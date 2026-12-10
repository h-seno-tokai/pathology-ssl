"""自己教師あり学習の手法（学習のエンジン ``pathssl.train.engine`` のプラグイン）．

- ``base``: 手法の共通の形（``Method``，``Built``）．
- ``registry``: 名前 → 手法（設定の ``ssl.method`` から選ぶ）．
- ``capi``: CAPI 型（CA．既定）．
- ``jepa_parts``: JEPA の系統の手法が共有する部品．
- ``regularizers``: 手法の損失に足す正則化（SACReg，Gram anchoring，MoE の補助の損失）．
"""
