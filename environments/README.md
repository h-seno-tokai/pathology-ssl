# environments

conda 環境の定義．

| ファイル | python | torch / CUDA | 対象 GPU |
|---|---|---|---|
| `environment.yml` | 3.12 | torch 2.14.0 / CUDA 13.0 | Ampere 以降（bf16 を使うため） |
| `eva.yml` | 3.12 | torch 2.14.0 / CUDA 13.0，kaiko-eva 0.4.2 | 公開ベンチマーク（`configs/bench/eva/`）用 |

PyTorch は PyPI の既定ビルド（CUDA 13.0）を使う．NVIDIA ドライバ 580 以上が必要．
pip で入れるパッケージは動作を確認した版に固定している（間接依存は作成時に解決される）．

## 作成

```bash
PYTHONNOUSERSITE=1 conda env create -f environments/environment.yml    # 環境名を変えるときは -n <name>
conda activate pathssl
pip install -e ".[dev]"
```
