# 学習

## 設定

設定は YAML を重ねて読む．共通の値のファイルに学習ごとのファイルを重ね，最後に `--set KEY=VALUE` で上書きする．
型と既定値は `src/pathssl/train/schema.py`．知らないキーと誤った `--set` は起動の前に止まる．`ssl.method` は必ず与える．

| ファイル | 中身 |
|---|---|
| `configs/train/base.yaml` | CAPI 型（`ssl.method: ca`）の共通の値．dense の ViT-S/14，2 次元の RoPE，register 16 |
| `configs/train/ca-d-s12-50m-rope-b256.yaml` | 探索の基準にした CAPI 型 ViT-S の 50M サンプルの学習 |
| `configs/train/scale/` | 計算量をそろえた CAPI 型の学習（ViT-S 165M・330M，ViT-B 330M・660M，ViT-L 3,250M，乱数を変えた ViT-B 330M の 2 本目） |
| `configs/train/dino/base.yaml` | DINOv2＋iBOT（`ssl.method: dino`）の共通の値 |
| `configs/train/dino/di-d-*-p14-k1024-sq50.yaml` | パッチ 14，2 次元の RoPE，プロトタイプ 1,024 個の DINOv2＋iBOT（ViT-S 50M，ViT-B 100M） |
| `configs/train/sweep/` | CAPI 型の探索の 320 本（ViT-S，各 50M サンプル．うち τs < τt の 13 本は学習していない） |

学習の名前は `<方法>-<D/M>-<大きさと深さ>-<サンプル数>-<その他>` の形にそろえている．
方法は CA（CAPI 型），DI（DINOv2＋iBOT），IJ（I-JEPA），D は dense，M は MoE，大きさと深さは S12（ViT-S，12 ブロック），B12，L24．
例: `CA-D-S12-165M`，`DI-D-B12-100M`．

データの場所は `paths.data_root` に与える（[data.md](data.md) の作業ディレクトリ）．`paths.*` の相対パスはリポジトリの根から読む．
手元の環境だけの値は，同じディレクトリの `base.local.yaml`（追跡しない）に書くと重ねて読まれる．

## 実行

```bash
# 1 GPU
pathssl-train run --config configs/train/base.yaml --config configs/train/scale/ca-d-s12-165m.yaml \
    --set paths.data_root=data/tcga --run-dir runs/CA-D-S12-165M

# データ並列（1 台の N 枚）
torchrun --standalone --nproc_per_node=3 -m pathssl.train run \
    --config configs/train/base.yaml --config configs/train/scale/ca-d-s12-165m.yaml \
    --set paths.data_root=data/tcga --run-dir runs/CA-D-S12-165M

# 再開（出力のディレクトリの最新の full_*.pt から）
pathssl-train run ... --run-dir runs/CA-D-S12-165M --resume latest

# 合成のデータで数ステップ回し，パラメータ数・速さ・メモリを表示する
pathssl-train check --config configs/train/base.yaml --config configs/train/scale/ca-d-b12-330m.yaml
```

- バッチは `optim.batch_size`（全 GPU の合計）．CAPI 型と I-JEPA は `optim.accum_steps` で勾配を蓄積できる（DINOv2＋iBOT は蓄積しない）．
  CAPI 型の Sinkhorn-Knopp は，蓄積しても 1 回の更新のすべての画像と GPU のトークンにまとめてかける．
- DINOv2＋iBOT は GPU ごとの枚数を不揃いにできる（例: バッチ 256 を 3 枚で 86・85・85）．
- 再開は，乱数の状態，データの読み出しの位置，学習率の予定を含めて，止めずに学習したときと同じ続きになる．

## 出力

`--run-dir` の下に書く．

| ファイル | 中身 |
|---|---|
| `config.yaml` | 重ねた後の設定 |
| `run_info.json`，`packages.txt` | コードのコミットと作業ツリーの差分のハッシュ，読み込んだ設定，パッケージの版，GPU |
| `scalars.csv`，`tb/` | 損失，学習率，速さ，学習中の評価（同じ値の CSV と TensorBoard） |
| `ckpt/teacher_<サンプル数>.pt` | teacher の重み（評価に使う） |
| `ckpt/full_<サンプル数>.pt` | 再開用の一式 |

## 探索

`configs/train/sweep/` の学習を，空いた GPU の枠へ 1 本ずつ入れる待ち行列で回す．1 枚の GPU に複数の学習を並べられる．

```bash
ls configs/train/sweep | sed 's/\.yaml$//' | tr a-z A-Z > queue.txt   # 1 行に 1 本の学習の名前
python scripts/sweep_queue.py --queue queue.txt --slots 0:3,1:3 --workers 8 \
    --runs runs/sweep --state runs/sweep/_queue \
    --set paths.data_root=data/tcga
python scripts/collect_sweep.py --runs runs/sweep --out runs/sweep/_summary   # runs.csv と history.csv
```

- 落ちた学習は，待ってから `--resume latest` で入れ直す．待ち行列のプロセスを起動し直すと，走っている学習を枠に戻す．
- `<state>/STOP` を置くと新しい学習を入れない．使い方の詳細は各台本の先頭の説明にある．

## 試験

```bash
PATHSSL_GOLDEN_TOLERANT=1 python -m pytest -q                 # GPU は要らない．外部に接続する試験は飛ばす
PATHSSL_GOLDEN_TOLERANT=1 python -m pytest -q --run-network   # GDC・IDC・Zenodo に接続する試験も実行する
```

`tests/golden/` の基準は PyTorch 2.14.0（CUDA 13.0 のビルド）で作った．版やビルドが違う環境で `PATHSSL_GOLDEN_TOLERANT=1` を与えないと，`test_family_matches_golden` はビット単位で比べられずに失敗する．`PATHSSL_GOLDEN_TOLERANT=1` のときは評価の回帰の基準（`tests/golden/eval/`）も近さで比べる（浮動小数は許容の中で比べ，表・配列・ファイルのハッシュは比べない）．

- `tests/fixtures/tcga_mini/` の TCGA のタイルで，CAPI 型と DINOv2＋iBOT を CPU で数回更新し，保存，再開，評価の読み込みまで確かめる．
- `tests/golden/` は学習の回帰の基準．同じ設定と乱数で数ステップ回した損失と重みの値を記録と比べる．
  GitHub Actions では CPU と PyTorch の版の違いを許して近さで比べ，基準を作った環境では `tests/golden/check_stage.sh` がビット単位で比べる．
