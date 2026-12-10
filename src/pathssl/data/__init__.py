"""TCGA 診断スライド（DX）を 392 px の JPEG タイルに変換し，WebDataset 形式のシャードにまとめるパイプライン．

``pathssl-data <サブコマンド>``（``python -m pathssl.data <サブコマンド>`` でも同じ）で実行する．サブコマンドは
manifest / masks / plan / run / gdc-download / idc-download / report / publish．
レシピのパラメータは ``configs/data/tcga.yaml``，実行環境に依存する値（パスなど）は CLI 引数か
ローカル設定（``*.local.yaml``）で与える．
"""
