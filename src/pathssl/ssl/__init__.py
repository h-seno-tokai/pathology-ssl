"""自己教師あり学習の部品．自己蒸留（DINO と iBOT）のヘッド，損失，隠し方と，I-JEPA の系譜（I-JEPA，V-JEPA 2.1，C-JEPA，
CAPI）の予測器，損失，隠し方．"""

from pathssl.ssl.heads import DINOHead, L2NormLinear, WeightNormLinear
from pathssl.ssl.jepa import (
    OnlineClustering, cluster_prediction_loss, gather_rows, latent_regression_loss,
    position_groups, position_information, random_slice, sacreg_loss, variance_covariance_loss,
)
from pathssl.ssl.losses import Centering, dino_loss_per_image, ibot_loss_per_image, kde_loss
from pathssl.masking import block_mask, ibot_masks, inverse_block_masks, multiblock_masks
from pathssl.ssl.predictor import (
    PRED_POS, CrossPredictor, Predictor, capi_predictor, gather_tokens, pred_pos_mem_of, pred_pos_of, sincos_2d, stack_layers,
)

__all__ = [
    "PRED_POS",
    "Centering", "CrossPredictor", "DINOHead", "L2NormLinear", "OnlineClustering", "Predictor",
    "WeightNormLinear",
    "block_mask", "capi_predictor", "pred_pos_of", "pred_pos_mem_of", "cluster_prediction_loss", "dino_loss_per_image", "gather_rows", "gather_tokens",
    "ibot_loss_per_image", "ibot_masks", "inverse_block_masks", "kde_loss", "latent_regression_loss",
    "multiblock_masks", "position_groups", "position_information", "random_slice", "sacreg_loss", "sincos_2d",
    "stack_layers", "variance_covariance_loss",
]
