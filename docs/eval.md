# 評価のデータ

評価は 4 種類．

| 評価 | コマンド | データ |
|---|---|---|
| 公開ベンチマーク（画像・スライドの分類） | `eva predict_fit`（kaiko.ai の eva 0.4.2）と `configs/bench/eva/` | PCam，CRC-100K，Camelyon16（Small），PANDA（Small） |
| パッチトークンの評価（画素ごとの 2 クラス分類） | `python -m pathssl.patch segpath-*` | SegPath の 8 課題 |
| TCGA のホールドアウトの特徴の評価（k 近傍など） | `pathssl-eval` | 事前学習のデータ（[data.md](data.md)）のホールドアウト |
| 悪性リンパ腫の病型，細胞核の数と種類 | `pathssl-bench`，`pathssl-patch nuclei-*` | 久留米大学の非公開データ |

以下のパスは例．`data/` の下に置く形で書く．

## 公開ベンチマーク（eva）

### 環境

eva は学習の環境と分けて作る（`environments/eva.yml`: Python 3.12，`torch==2.14.0`，`torchvision==0.29.0`，`kaiko-eva[vision]==0.4.2`，
`jsonargparse[omegaconf]==4.42.0`，`omegaconf==2.3.0`，`lightning==2.4.0`，`torchmetrics==1.6.0`）．

```bash
conda env create -f environments/eva.yml
conda activate pathssl-eva
pip install -e .
```

eva の設定（`configs/bench/eva/*.yaml`）は eva 0.4.2 の `configs/vision/pathology/offline/classification/` の設定の backbone を
`pathssl.bench.eva.build` に替えたもの．課題の定義・分割・ヘッド・学習の値は eva のまま．

### PCam（PatchCamelyon）

- 取得元: Zenodo record 2546921（`https://zenodo.org/records/2546921`）．プロジェクトのページ `https://github.com/basveeling/pcam`．
- 96 × 96 px，327,680 枚（train 262,144，valid 32,768，test 32,768）．2 クラス（転移あり / なし）．

| ファイル | バイト | md5（Zenodo） |
|---|---|---|
| `camelyonpatch_level_2_split_train_x.h5.gz` | 6,421,353,462 | `1571f514728f59376b705fc836ff4b63` |
| `camelyonpatch_level_2_split_train_y.h5.gz` | 21,378 | `35c2d7259d906cfc8143347bb8e05be7` |
| `camelyonpatch_level_2_split_valid_x.h5.gz` | 805,965,320 | `d5b63470df7cfa627aeec8b9dc0c066e` |
| `camelyonpatch_level_2_split_valid_y.h5.gz` | 3,038 | `2b85f58b927af9964a4c15b8f7e8f179` |
| `camelyonpatch_level_2_split_test_x.h5.gz` | 800,875,929 | `d8c2d60d490dbd479f8199bdfa0cf6ec` |
| `camelyonpatch_level_2_split_test_y.h5.gz` | 3,040 | `60a7035772fbdb7f34eb86d4420cf66a` |

展開した `.h5` の md5（eva 0.4.2 の `PatchCamelyon` が確かめる値）:

| ファイル | バイト | md5 |
|---|---|---|
| `camelyonpatch_level_2_split_train_x.h5` | 7,248,299,800 | `01844da899645b4d6f84946d417ba453` |
| `camelyonpatch_level_2_split_train_y.h5` | 264,192 | `0781386bf6c2fb62d58ff18891466aca` |
| `camelyonpatch_level_2_split_valid_x.h5` | 906,040,528 | `81cf9680f1724c40673f10dc88e909b1` |
| `camelyonpatch_level_2_split_valid_y.h5` | 34,816 | `94d8aacc249253159ce2a2e78a86e658` |
| `camelyonpatch_level_2_split_test_x.h5` | 906,040,528 | `2614b2e6717d6356be141d9d6dbfcb7e` |
| `camelyonpatch_level_2_split_test_y.h5` | 34,816 | `11ed647efe9fe457a4eb45df1dba19ba` |

```bash
mkdir -p data/patch_camelyon && cd data/patch_camelyon
for s in train valid test; do for k in x y; do
  f=camelyonpatch_level_2_split_${s}_${k}.h5
  curl -L -o $f.gz "https://zenodo.org/records/2546921/files/$f.gz?download=1"
  gunzip $f.gz
done; done
md5sum *.h5    # 上の表と照合する
```

置き場所: `data/patch_camelyon/camelyonpatch_level_2_split_{train,valid,test}_{x,y}.h5`．

### CRC-100K（NCT-CRC-HE-100K と CRC-VAL-HE-7K）

- 取得元: Zenodo record 1214456（v0.1．`https://zenodo.org/records/1214456`）．
- 224 × 224 px，0.5 µm/px，9 クラス（ADI，BACK，DEB，LYM，MUC，MUS，NORM，STR，TUM）．学習 100,000 枚，検証 7,180 枚．
- 使うのは Macenko の方法で色を正規化した `NCT-CRC-HE-100K.zip`（`NCT-CRC-HE-100K-NONORM.zip` は使わない）．

| ファイル | バイト | md5（Zenodo） |
|---|---|---|
| `NCT-CRC-HE-100K.zip` | 11,690,284,003 | `6fd702d11df6292bc054397ae038a464` |
| `CRC-VAL-HE-7K.zip` | 800,276,929 | `2fd1651b4f94ebd818ebf90ad2b6ce06` |

```bash
mkdir -p data/crc && cd data/crc
for z in NCT-CRC-HE-100K.zip CRC-VAL-HE-7K.zip; do
  curl -L -o $z "https://zenodo.org/records/1214456/files/$z?download=1"
done
md5sum *.zip
unzip -q NCT-CRC-HE-100K.zip && unzip -q CRC-VAL-HE-7K.zip
find . -name '*.tif' | wc -l    # 107180
```

置き場所: `data/crc/NCT-CRC-HE-100K/<クラス>/*.tif`（学習）と `data/crc/CRC-VAL-HE-7K/<クラス>/*.tif`（検証）．展開後 約 16 GB．
eva の設定のまま，検証と試験に同じ組（CRC-VAL-HE-7K）を使う．

### Camelyon16（Small）

- 取得元: AWS Open Data の `s3://camelyon-dataset/CAMELYON16/`（`us-west-2`．`--no-sign-request` で取れる．AWS のアカウントは要らない）．
  配布元は Radboud University Medical Center．`https://registry.opendata.aws/camelyon/`．
- WSI 399 枚（`images/` に normal 159，tumor 111，test 129．TIFF），合計 752,504,810,458 バイト．
  全ファイルの md5 は同じ場所の `CAMELYON16/checksums.md5`（`md5sum -c` で照合できる）．
- 正解は `CAMELYON16/evaluation/reference.csv`（12,182 バイト，md5 `14db5d2ce452afb3e804c6a6574fb992`）．

```bash
aws s3 cp --no-sign-request --recursive s3://camelyon-dataset/CAMELYON16/images/ data/camelyon16_src/images/
aws s3 cp --no-sign-request s3://camelyon-dataset/CAMELYON16/evaluation/reference.csv data/camelyon16_src/evaluation/
aws s3 cp --no-sign-request s3://camelyon-dataset/CAMELYON16/checksums.md5 data/camelyon16_src/
cd data/camelyon16_src && grep -E ' \*(images|evaluation)/' checksums.md5 | md5sum -c
```

eva 0.4.2 の `Camelyon16` は元の配布の形を読む．配布の `images/` を次の形に並べ直し，`testing/reference.csv`（見出しなし，
1 列目が拡張子のない ID，2 列目が `normal` か `tumor`）を作る．

```
data/camelyon16/
  training/normal/normal_*.tif    159 枚
  training/tumor/tumor_*.tif      111 枚
  testing/images/test_*.tif       129 枚
  testing/reference.csv           129 行（例: test_001,tumor）
```

```bash
src=data/camelyon16_src; dst=data/camelyon16
mkdir -p $dst/training/normal $dst/training/tumor $dst/testing/images
mv $src/images/normal_*.tif $dst/training/normal/
mv $src/images/tumor_*.tif  $dst/training/tumor/
mv $src/images/test_*.tif   $dst/testing/images/
python - <<'EOF'
import csv
with open("data/camelyon16_src/evaluation/reference.csv") as fi, open("data/camelyon16/testing/reference.csv", "w", newline="") as fo:
    w = csv.writer(fo)
    for r in csv.DictReader(fi):
        if r["image"].startswith("test_"):
            w.writerow([r["image"][:-4], r["type"]])
EOF
```

分割は eva のまま（学習 216，検証 54，試験 129．検証のスライドは eva のコードの固定の一覧）．

### PANDA（Small）

- 取得元: Kaggle のコンペティション `prostate-cancer-grade-assessment`（`https://www.kaggle.com/competitions/prostate-cancer-grade-assessment/data`）．
  Kaggle のアカウントと API のトークンが要る．取得の前に，コンペティションのページで規約に同意しておく．
- 使うのは `train_images/`（10,616 枚の `.tiff`，合計 372,258,434,552 バイト）と `train.csv`．`train_label_masks/` は使わない．
  Kaggle は md5 を出していない．手元の `train.csv` は md5 `ba924de216a65a3975c06a133b382c2e`．
- eva は実行のときに，ラベルのノイズの表 `train_with_noisy_labels.csv` を
  `https://raw.githubusercontent.com/analokmaus/kaggle-panda-challenge-public/master/train.csv` から
  `$EVA_HOME/data/panda/`（既定は `~/.cache/eva/data/panda/`）に取り，md5 `5e4bfc78bda9603d2e2faf3ed4b21dfa` を確かめる．

```bash
kaggle competitions download -c prostate-cancer-grade-assessment -p data/panda_src
unzip -q data/panda_src/prostate-cancer-grade-assessment.zip 'train_images/*' train.csv \
  -d data/panda/prostate-cancer-grade-assessment
```

置き場所:

```
data/panda/prostate-cancer-grade-assessment/
  train.csv
  train_images/<image_id>.tiff    10,616 枚
```

eva 0.4.2 の `PANDASmall` は，`train_images/` の枚数が表の行数（10,616）と同じことを確かめ，ノイズの表で絞ってから，
ISUP の等級で層別に学習 10%，検証 5%，試験 5%（種 42）を選ぶ．開くのはそのうちの 1,902 枚．
`train_images/` には 10,616 枚すべての名前が要るが，使わないものは元の置き場へのシンボリックリンクでよい．

### 実行

課題ごと・モデルごとに `eva predict_fit` を 1 回実行する．backbone は環境変数で渡す．

| 環境変数 | 内容 |
|---|---|
| `PATHSSL_CKPT` | 評価する teacher（`teacher_*.pt`） |
| `PATHSSL_PRESET` | ckpt がないとき，乱数の重みで作る構成の名前 |
| `PATHSSL_ITERS` | 反復回数（Recurrent Depth の構成だけ） |
| `PATHSSL_READOUT` | 読み出しの上書き（`cls` か `mean`） |
| `IN_FEATURES` | 特徴の次元（ViT-S 384，ViT-B 768，ViT-L 1024） |
| `DATA_ROOT` | データの置き場（上の各節） |
| `EMBEDDINGS_ROOT` | 特徴の書き出し先 |
| `OUTPUT_ROOT` | 学習の記録と結果（`results.json`）の置き場 |
| `MODEL_NAME` | 書き出し先の名前に使う |
| `N_RUNS` | ヘッドの学習の回数（既定: PCam 5，CRC 5，Camelyon16 20，PANDA 20） |

```bash
export PATHSSL_CKPT=runs/<学習の名前>/ckpt/teacher_<サンプル数>.pt MODEL_NAME=<学習の名前> IN_FEATURES=384
DATA_ROOT=data/patch_camelyon EMBEDDINGS_ROOT=data/embeddings OUTPUT_ROOT=logs/$MODEL_NAME/patch_camelyon \
  eva predict_fit --config configs/bench/eva/patch_camelyon.yaml
DATA_ROOT=data/crc EMBEDDINGS_ROOT=data/embeddings OUTPUT_ROOT=logs/$MODEL_NAME/crc \
  eva predict_fit --config configs/bench/eva/crc.yaml
DATA_ROOT=data/camelyon16 EMBEDDINGS_ROOT=data/embeddings/$MODEL_NAME/camelyon16_small OUTPUT_ROOT=logs/$MODEL_NAME/camelyon16_small \
  eva predict_fit --config configs/bench/eva/camelyon16_small.yaml
DATA_ROOT=data/panda/prostate-cancer-grade-assessment EMBEDDINGS_ROOT=data/embeddings/$MODEL_NAME/panda_small \
  OUTPUT_ROOT=logs/$MODEL_NAME/panda_small eva predict_fit --config configs/bench/eva/panda_small.yaml
```

PCam と CRC の設定は `EMBEDDINGS_ROOT/<MODEL_NAME>/<課題>` に書く．Camelyon16 と PANDA の設定は `EMBEDDINGS_ROOT` にそのまま書くので，
モデルと課題ごとに別のディレクトリを与える．

## SegPath（8 課題）

- 取得元: Zenodo（課題ごとに 1 レコード）．1 枚 984 × 984 px の H&E と 2 値のマスク（`<抗原>_<種類>_<スライド>_<x>_<y>_HE.png`，`_mask.png`）の tar.gz と，
  公式の分割（`train_val_test`）の表 `<抗原>_fileinfo.csv`．各レコードに同じ `LICENSE`（314 バイト，md5 `704cb8559a5b5ac27cd19011dc39662f`）．

| 課題 | Zenodo record | tar.gz | バイト | md5 | fileinfo.csv の md5 |
|---|---|---|---|---|---|
| 上皮 | 7412731 | `panCK_Epithelium.tar.gz` | 50,949,978,669 | `48fc1166a5750b290a545dac5cc38295` | `6fbc57adbf3144b6382d831d37a603a8` |
| 平滑筋 | 7412732 | `aSMA_SmoothMuscle.tar.gz` | 61,090,362,315 | `ac4480796d04ab9eac8fb9cf2a1833d0` | `3bca3522bae3d18d602722da82c3bd2b` |
| 赤血球 | 7412580 | `CD235a_RBC.tar.gz` | 48,562,564,543 | `4237f99d53b62d726f501a6e70b626cf` | `eb71479d8cb2f62c0f39966a739d9911` |
| 内皮 | 7412512 | `ERG_Endothelium.tar.gz` | 20,956,731,834 | `836d87856cacb857ac37d1fe1a76b509` | `8d6e0f4ec88f068553cb30d8f8f24840` |
| 白血球 | 7412739 | `CD45RB_Leukocyte.tar.gz` | 48,038,556,007 | `a228f4312d81dc80c112f195b9ad4029` | `08b4196f1e41018968938d9e0e80c53b` |
| リンパ球 | 7412529 | `CD3CD20_Lymphocyte.tar.gz` | 23,694,062,772 | `91dc9d637eb034535dc9bbae3739078d` | `68089ce00cfaff1284e5b2357b619191` |
| 骨髄系 | 7412690 | `MNDA_MyeloidCell.tar.gz` | 27,341,828,567 | `49e9ffcf13d012a220cbe5c06ff24169` | `30bd7b0ee60c96b2628724cdcfb622bb` |
| 形質細胞 | 7412500 | `MIST1_PlasmaCell.tar.gz` | 24,891,504,922 | `46b5aa5eb06d61fd8157e357cea58ba8` | `e783bff4dabff3aee1ddccae86d4c837` |

tar.gz の合計 305,525,589,629 バイト．`segpath-cut` は tar.gz を展開せずに先頭から読むので，展開の置き場は要らない．

### 取得

`segpath-cut` は，md5 を確かめた印 `<ファイル>.md5ok` のある tar.gz だけを切り分ける．取得して md5 を確かめたら印を置く．

```bash
mkdir -p data/segpath/zenodo && cd data/segpath/zenodo
while read rec ab task tmd5 fmd5; do
  curl -L -o ${ab}_${task}.tar.gz "https://zenodo.org/records/$rec/files/${ab}_${task}.tar.gz?download=1"
  curl -L -o ${ab}_fileinfo.csv   "https://zenodo.org/records/$rec/files/${ab}_fileinfo.csv?download=1"
  echo "$tmd5  ${ab}_${task}.tar.gz" | md5sum -c && echo $tmd5 > ${ab}_${task}.tar.gz.md5ok
  echo "$fmd5  ${ab}_fileinfo.csv"   | md5sum -c
done <<'EOF'
7412731 panCK Epithelium 48fc1166a5750b290a545dac5cc38295 6fbc57adbf3144b6382d831d37a603a8
7412732 aSMA SmoothMuscle ac4480796d04ab9eac8fb9cf2a1833d0 3bca3522bae3d18d602722da82c3bd2b
7412580 CD235a RBC 4237f99d53b62d726f501a6e70b626cf eb71479d8cb2f62c0f39966a739d9911
7412512 ERG Endothelium 836d87856cacb857ac37d1fe1a76b509 8d6e0f4ec88f068553cb30d8f8f24840
7412739 CD45RB Leukocyte a228f4312d81dc80c112f195b9ad4029 08b4196f1e41018968938d9e0e80c53b
7412529 CD3CD20 Lymphocyte 91dc9d637eb034535dc9bbae3739078d 68089ce00cfaff1284e5b2357b619191
7412690 MNDA MyeloidCell 49e9ffcf13d012a220cbe5c06ff24169 30bd7b0ee60c96b2628724cdcfb622bb
7412500 MIST1 PlasmaCell 46b5aa5eb06d61fd8157e357cea58ba8 e783bff4dabff3aee1ddccae86d4c837
EOF
```

Zenodo は 1 接続あたりが遅いので，大きいファイルは範囲要求（`curl -r`）で分けて並列に取ると速い．

置き場所:

```
data/segpath/zenodo/
  <抗原>_<種類>.tar.gz
  <抗原>_<種類>.tar.gz.md5ok
  <抗原>_fileinfo.csv
```

### 前処理（切り分け）

設定は `configs/patch/base.yaml` の `segpath` の節（課題，`n_train: 2000`，`n_val: 500`，`seed: 0`）．置き場は `paths.segpath_zenodo` と
`paths.segpath_tiles` で与える（`configs/patch/base.local.yaml`（`.gitignore` 済み）か `--config` で足す YAML）．

```yaml
# configs/patch/base.local.yaml の例
paths:
  segpath_zenodo: data/segpath/zenodo
  segpath_tiles: data/segpath/tiles
  out: results/patch
  hf_cache: data/hf_cache
```

```bash
python -m pathssl.patch segpath-cut --config configs/patch/base.yaml          # 8 課題（--task で絞れる）
```

課題ごとに，公式の分割の学習用から 2,000 枚，検証用から 500 枚の元の画像を固定の乱数で選び（評価用はすべて），
中央の 768 × 768 を 256 × 256 の 3 × 3 枚に分け，画像は双三次補間，マスクは最近傍で 224 × 224 にする．
出力は `data/segpath/tiles/<課題>/{train,val,test}/<名前>_HE.png`，`_mask.png` と `index.csv`．8 課題で 約 27 GB．

| 課題 | 学習（元の画像 / 入力） | 検証 | 評価 |
|---|---|---|---|
| panCK_Epithelium | 2,000 / 18,000 | 500 / 4,500 | 2,338 / 21,042 |
| aSMA_SmoothMuscle | 2,000 / 18,000 | 500 / 4,500 | 2,941 / 26,469 |
| CD235a_RBC | 2,000 / 18,000 | 500 / 4,500 | 2,090 / 18,810 |
| ERG_Endothelium | 2,000 / 18,000 | 500 / 4,500 | 537 / 4,833 |
| CD45RB_Leukocyte | 2,000 / 18,000 | 500 / 4,500 | 2,299 / 20,691 |
| CD3CD20_Lymphocyte | 2,000 / 18,000 | 500 / 4,500 | 738 / 6,642 |
| MNDA_MyeloidCell | 2,000 / 18,000 | 500 / 4,500 | 926 / 8,334 |
| MIST1_PlasmaCell | 2,000 / 18,000 | 500 / 4,500 | 964 / 8,676 |

### 評価

```bash
python -m pathssl.patch segpath --config configs/patch/base.yaml --config configs/patch/models.yaml   # モデルごと・課題ごと
python -m pathssl.patch segpath-summary --config configs/patch/base.yaml --config configs/patch/models.yaml
```

`models.yaml` には評価するモデルを書く（例: `models: [{name: CA-D-S12-50M, ckpt: runs/CA-D-S12-50M/ckpt/teacher_<サンプル数>.pt}, {name: UNI2-h, kind: uni2h}]`）．
結果は `paths.out/segpath/<モデル>/`．指標は評価用の全画素をまとめた Dice と，スライドを単位にしたブートストラップの区間．

## TCGA のホールドアウトの評価（`pathssl-eval`）

[data.md](data.md) で作ったデータを使う．学習の設定と同じ `paths.data_root`（作業ディレクトリ）と `paths.reserved`（交差ブロックの患者の一覧）を与える．

```bash
pathssl-eval features --ckpt runs/<学習の名前>/ckpt/teacher_<サンプル数>.pt --set holdout \
  --config configs/train/base.yaml --config configs/train/base.local.yaml
pathssl-eval report --dir runs/<学習の名前>/eval/teacher_<サンプル数> \
  --config configs/train/base.yaml --config configs/train/base.local.yaml
```

- `features --set holdout`: ホールドアウトの 1,218 枚（991 人）から，スライドと倍率ごとに 64 枚（`--tiles`）のタイルの特徴を取り出す．
- `report`: がん種の k 近傍の balanced accuracy（`knn_project`），がん種を条件にした施設の k 近傍（`inst_given_project`），施設を条件にしたがん種の k 近傍（`project_given_inst`），実効ランク（`effective_rank`）など（`report.json` と `report.csv`）．
- 出力先の既定は `runs/<学習の名前>/eval/<チェックポイントの名前>/`（`features` は `holdout.pt` を書く）．`--out-dir` で変えられる．
- 学習中の軽い評価に使う固定のタイルは `pathssl-train probe-set --config ...`（`paths.probe` に書く）で作る．

## 久留米大学の非公開データの評価

悪性リンパ腫の H&E 染色の WSI と画像を使う 3 つの課題（病型のスライド分類，細胞核の数の回帰，細胞核の種類の分類）と，その軽い版の内容と統計．
データは公開しない．評価の手順は，同じ形のデータを用意すれば同じコードで再現できる．

事前学習の TCGA には DLBCL の WSI が 44 枚（全体 11,772 枚の約 0.4%）含まれ，FL と Reactive は含まれない．

### 1. 病型のスライド分類

- 課題: 症例の WSI から 3 つの病型（Reactive，FL，DLBCL）を当てる 3 クラス分類．
- 正解: 症例に付いた病型のラベル．
- 症例: ラベルのある 1,494 症例（Reactive 397，FL 488，DLBCL 609）から，タイルの候補が 100 枚に満たない 8 症例（Reactive 1，FL 3，DLBCL 4）を除き，各クラスから 396 症例ずつ選んだ計 1,188 症例．
- タイル: 40x の 448×448 を LANCZOS で 224×224（20x 相当）に縮めたもの．GrandQC でアーティファクトのない組織と判定されたマスから 1 症例 100 枚を選ぶ（計 118,800 枚）．
- 特徴: 凍結したエンコーダの画像全体の表現．DINOv2+iBOT と UNI2-h・Virchow2 は CLS，CAPI 型は predictor で束ねた表現とパッチトークンの平均の 2 通り．
- ヘッド: ABMIL（線形 D→128，gated attention，100 枚の重み付き和，分類器 128→128→64→3．dropout なし）．AdamW（学習率 1e-3，weight decay 0.01），バッチ 32 症例，最大 100 エポック，検証用の症例の損失が 20 エポック下がらなければ止める．
- 分け方: 症例を病型で層別した 5 分割（StratifiedKFold，shuffle，random_state 0）．テスト用 1，検証用 1，学習用 3 を入れ替えて 5 回．ABMIL の初期値の乱数を変えて 5 回（種 0〜4）．
- 指標: 5 つのテスト用の予測を合わせた全症例の正解率を種ごとに求め，5 回の平均．95% 区間は，症例ごとの 5 回の正誤の平均を症例単位で復元抽出（2,000 回）したもの（事前学習の乱数によるばらつきは含まない）．あわせて AUROC とクラスごとの正解率（各 396 症例）．

### 2. 細胞核の数の回帰

- 課題: 40x の 224×224 の領域（約 59 µm 四方）に含まれる 4 種類の細胞核（round medium，centrocyte，centroblast，cleaved large）の数を，パッチトークンから当てる回帰．
- 正解の作り方:
  - 細胞核の輪郭と重心は CellViT++（注釈で調整したもの）の検出．大津の二値化と GrandQC の両方が組織と判定した範囲の核だけを使う．
  - 重心が領域の中にある核を数える．種類は，重心を中心に切り出した 64×64 の画像と輪郭のマスクを入れる専用の細胞核分類器（4 種類と「判定保留」の 5 出力）の最大の確率のクラスとし，判定保留は数えない．
  - 正解は分類器の判定であり，病理医が数えた数ではない（同じ手法の分類器の 4 種類の正解率は約 78%）．
- 症例と領域: 1,494 症例から，細胞核の種類の注釈がある 69 症例（分類器の学習に使った症例）を除き，領域を選べた 1,425 症例から 25 領域ずつ，計 35,625 領域．
- 統計: 1 領域の核は平均 55.2 個．種類の割合は round medium 44.8%，centrocyte 35.8%，centroblast 6.4%，cleaved large 2.5%，判定保留 10.5%．centroblast が 0 個の領域は 30%，cleaved large が 0 個の領域は 35%．
- ヘッド: パッチトークンを格子に戻し，1×1 畳み込み（D→256），3×3 畳み込み 2 回，1×1 畳み込み（256→4）で種類ごとの密度の地図を出し，その和を領域の数とする．損失は絶対誤差．
- 分け方: 症例を病型で層別した 5 分割（スライド分類とは別の分割．同じ症例の領域は学習用とテスト用に分かれない）．ヘッドの乱数を変えて 3 回（計 15 回の学習）．
- 指標: 種類ごとの MAE を，学習用の領域の中央値を常に答えたときの MAE で割り，4 種類で平均した値（正規化した MAE．1 なら画像を見ないのと同じ，0 なら誤差なし．小さいほどよい）．95% 区間は症例単位のブートストラップ．あわせて種類ごとの MAE（個/領域）．

### 3. 細胞核の種類の分類

- 課題: 細胞核を 4 クラス（round medium，centrocyte，centroblast，cleaved large）に分ける．
- 正解: 病理医が付けた細胞核の輪郭と種類．
- 画像: 40x（0.2625 µm/px）の 450×450 の画像（約 113 µm 四方）．種類の付いた画像は 31 症例の 36 枚（Reactive 15 枚，FL 10 枚，DLBCL 10 枚，AITL 1 枚）．
- 使う核: 画像の端にかかる核には種類が付かないので，端に接する核の輪郭が届く範囲（帯の幅は中央値 22 px，最大 65 px）より内側に輪郭が収まる核だけを使う．計 2,830 個（round medium 1,227，centrocyte 1,104，centroblast 337，cleaved large 162）．
- 分け方: 25 症例を 5 組に分けた症例単位の交差検証．各組の評価用は Reactive 2 症例，FL 2 症例，DLBCL 1 症例．5 組に入らない 6 症例（DLBCL 5，AITL 1）は常に学習用．

  | 組 | 評価用の核 round medium | centrocyte | centroblast | cleaved large | 計 | 学習用の核 |
  |---|---|---|---|---|---|---|
  | 1 | 313 | 212 | 39 | 30 | 594 | 2,236 |
  | 2 | 162 | 203 | 68 | 29 | 462 | 2,368 |
  | 3 | 154 | 190 | 48 | 22 | 414 | 2,416 |
  | 4 | 265 | 204 | 27 | 17 | 513 | 2,317 |
  | 5 | 207 | 155 | 16 | 18 | 396 | 2,434 |

- 入力: 縮尺を変えずに切り出した 224×224．
- ヘッド（3 通り．エンコーダは凍結）:
  - 線形: パッチトークンの格子を画素の位置に双線形補間し，多クラスのロジスティック回帰を当てる．学習は，学習用の画像から位置をずらした 224×224 を 32 個切り出して 90 度の回転と反転で 8 通りにし，切り出しに収まる核の輪郭の中から切り出し 1 枚あたり 64 画素を抜き出す．クラスの核の数の逆数で重みを付ける．正則化の係数は学習用の症例を 4 組に分けた内側の交差検証の macro-F1 で選ぶ．予測は，核を中心にした切り出しの輪郭の中の画素の確率の平均が最大のクラス．
  - 全層の平均: 凍結した ViT の全ブロックの出力を読むヘッド．ブロックごとに LayerNorm と共通の線形層を通し，ブロック・種類・位置の埋め込みを足し，学習するベクトル 1 個を先頭に置いた 2 層の Transformer と MLP で 4 クラスに分ける．入力は，ブロックごとに核の範囲のパッチトークンを覆う割合で平均した 1 個．
  - 全層のトークン: 同じ形で，各ブロックの核の輪郭が覆うパッチトークンと CLS・register をそのまま入れる．
  - 全層の 2 つは，エポック数を内側の 4 組の交差検証で決める．値は回転と反転の平均を取らないものと，8 通りの変換の確率を平均したものの両方．
- 指標: 核ごとの予測から組ごとに accuracy と macro-F1 を求め，5 組の平均（と標準偏差）．
- 参考: 同じ 5 組で学習・評価したこの課題専用の細胞核分類器は accuracy 79.7 ± 5.7%，macro-F1 0.732 ± 0.054．

### 4. 学習中の軽い評価

探索と学習の経過の比較に使う，速く測れる版．本番と同じ前処理で，件数を減らしている．

- 細胞核の種類（軽い版）: 3 と同じデータと線形のヘッドで，学習の切り出しを 32 から 8 に，変換を 8 通りから 2 通りに，正則化の係数の候補を 4 個に，内側の交差検証を 2 組に減らしたもの．macro-F1．
- 病型（軽い版）: 各クラス 96 症例，計 288 症例．1 症例 16 枚のタイル（20x 相当の 224×224，計 4,608 枚）の画像全体の表現を症例ごとに平均し，近い症例 10 例の多数決で 3 つの病型を当てる．病型ごとの正解率の平均．

### コマンド

データは公開しない．同じ形のデータ（スライド，症例のラベル，核の表と輪郭）を用意すれば，次のコマンドで同じ手順を回せる．
設定は `configs/bench/base.yaml` と `configs/patch/base.yaml` に，パス・クラス・分け方を書いた設定を重ねる．

```bash
pathssl-bench prepare --config configs/bench/base.yaml --config <設定>   # 症例の表，タイルの選択，分割
pathssl-bench extract --config configs/bench/base.yaml --config <設定>   # タイルの特徴と領域
pathssl-bench tokens  --config configs/bench/base.yaml --config <設定>   # 領域のパッチトークン
pathssl-bench cls     --config configs/bench/base.yaml --config <設定> --tag <タグ>   # 病型のスライド分類（ABMIL）
pathssl-bench count   --config configs/bench/base.yaml --config <設定> --tag <タグ>   # 細胞核の数の回帰
pathssl-bench summary --config configs/bench/base.yaml --config <設定>
pathssl-patch nuclei-prepare --config configs/patch/base.yaml --config <設定>        # 細胞核の種類
pathssl-patch nuclei --config configs/patch/base.yaml --config <設定>
pathssl-patch nuclei-summary --config configs/patch/base.yaml --config <設定>
```

## 比べるモデルの重み

重みは本リポジトリに含めない．利用者がそれぞれの条件に同意して取得する．

| モデル | 取得元 | 条件 | 使ったリビジョン |
|---|---|---|---|
| UNI2-h | Hugging Face `MahmoodLab/UNI2-h`（`config.json`，`pytorch_model.bin` 2,725,669,217 バイト） | 承認制（Hugging Face のアカウントの主のメールが所属機関のものであること，利用規約への同意）．CC BY-NC-ND 4.0 | `d517a8dd47902dd7c308b3c36f63bce47e7b9a43` |
| Virchow2 | Hugging Face `paige-ai/Virchow2`（`config.json`，`model.safetensors` 2,525,001,112 バイト） | 承認制（同上）．CC BY-NC-ND 4.0 | `3158645804b69e3f3bc4439d4116edddf0840a72` |
| kaiko.ai ViT-S/16 | `https://github.com/kaiko-ai/towards_large_pathology_fms/releases/download/0.0.1/vits16.pth`（86,708,934 バイト，SHA-256 `4a117a8138420036ef2319122c8cdc5f7c43ef3f621960a62770c8a920accb0e`） | Kaiko Non-Commercial Public License | リリース 0.0.1 |

```bash
hf auth login
hf download MahmoodLab/UNI2-h config.json pytorch_model.bin --cache-dir data/hf_cache
hf download paige-ai/Virchow2 config.json model.safetensors --cache-dir data/hf_cache
```

設定の `paths.hf_cache` にこの置き場を与えると，評価はキャッシュからオフライン（`HF_HUB_OFFLINE=1`）で読む．

## 利用条件と引用

| データ | ライセンス | 引用 |
|---|---|---|
| PCam | CC0 1.0（プロジェクトのページの表示．Zenodo のレコードの表示は MIT） | Veeling et al., "Rotation Equivariant CNNs for Digital Pathology", MICCAI 2018, arXiv:1806.03962．Camelyon16 の論文も |
| NCT-CRC-HE-100K，CRC-VAL-HE-7K | CC BY 4.0 | Kather et al., Zenodo, doi:10.5281/zenodo.1214456．Kather et al., PLOS Medicine 16(1):e1002730, 2019 |
| Camelyon16 | CC0 1.0（配布の `license.txt`，AWS Open Data のページ） | Ehteshami Bejnordi et al., JAMA 318(22):2199–2210, 2017, doi:10.1001/jama.2017.14585 |
| PANDA | CC BY-NC-SA 4.0（challenge のページの表記は "CC BY-SA-NC 4.0"）．非商用に限る | Bulten et al., "Artificial intelligence for diagnosis and Gleason grading of prostate cancer: the PANDA challenge", Nature Medicine 28:154–163, 2022, doi:10.1038/s41591-021-01620-2 |
| PANDA のノイズの表（`train_with_noisy_labels.csv`） | MIT（`analokmaus/kaggle-panda-challenge-public`） | — |
| SegPath | CC BY-NC-SA 4.0．非商用に限る | Komura et al., "Restaining-based annotation for cancer histology segmentation to overcome annotation-related limitations among pathologists", Patterns 4(2):100688, 2023, doi:10.1016/j.patter.2023.100688 |
| eva（評価の枠組み．パッケージと `configs/bench/eva/` の設定） | Apache-2.0 | kaiko.ai et al., "eva: Evaluation framework for pathology foundation models", MIDL 2024 |
| UNI2-h | CC BY-NC-ND 4.0．承認制．非商用の学術研究に限る．重みとその派生物（出力から作ったデータセットなど）を配らない | Chen et al., "Towards a general-purpose foundation model for computational pathology", Nature Medicine 30:850–862, 2024, doi:10.1038/s41591-024-02857-3 |
| Virchow2 | CC BY-NC-ND 4.0．承認制．非商用の学術研究に限る．重みとその派生物を配らない | Zimmermann et al., "Virchow2: Scaling Self-Supervised Mixed Magnification Models in Pathology", arXiv:2408.00738, 2024 |

SegPath の画像ごとの値（評価用の入力ごとの F1 の重み付きの平均）は THUNDER（Marza et al., arXiv:2507.07860）と同じ式で求める．
