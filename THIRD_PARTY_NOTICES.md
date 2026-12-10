# 第三者の著作物の表示

## CAPI（facebookresearch/capi）

次のファイルの一部は，CAPI の公開コード（https://github.com/facebookresearch/capi）の式と手順に合わせて書いた．
Copyright (c) Meta Platforms, Inc. and affiliates. Licensed under the Apache License, Version 2.0（全文は `LICENSES/Apache-2.0.txt`）．

- `src/pathssl/nn/pos/rope2d.py`（2 次元の RoPE．角度の並べ方と計算の精度を変えた）
- `src/pathssl/nn/droppath.py`，`src/pathssl/nn/init.py`，`src/pathssl/nn/norm.py`，`src/pathssl/backbone/vit.py`
- `src/pathssl/masking/blocks.py`，`src/pathssl/masking/registry.py`，`src/pathssl/masking/select.py`
- `src/pathssl/ssl/heads.py`，`src/pathssl/ssl/jepa.py`，`src/pathssl/ssl/predictor.py`
- `src/pathssl/train/engine.py`，`src/pathssl/train/schema.py`
- `src/pathssl/methods/capi.py`，`src/pathssl/methods/jepa_base.py`，`src/pathssl/methods/jepa_parts.py`

Darcet et al., "Cluster and Predict Latent Patches for Improved Masked Image Modeling", arXiv:2502.08769, 2025.

## eva（kaiko-ai/eva）

`configs/bench/eva/` の `patch_camelyon.yaml`，`crc.yaml`，`camelyon16_small.yaml`，`panda_small.yaml` は，eva 0.4.2 の
`configs/vision/pathology/offline/classification/` の同じ名前のファイルを元に，`ClassificationEmbeddingsWriter` の backbone を
`ModelFromFunction`（`pathssl.bench.eva.build`）に替えたもの．変えた箇所は各ファイルの頭に書いた．
Copyright kaiko.ai. Licensed under the Apache License, Version 2.0（全文は `configs/bench/eva/LICENSE`）．

kaiko.ai, I. Gatopoulos, N. Känzig, R. Moser, S. Otálora, "eva: Evaluation framework for pathology foundation models", MIDL 2024.
