# 事前学習のデータ

TCGA の FFPE 診断スライド（GDC の `experimental_strategy = Diagnostic Slide`，以下 DX）から，組織のタイルを 392 × 392 px の JPEG にして，
WebDataset 形式の tar シャードと Parquet のメタデータにまとめる．コマンドは `pathssl-data`．
各サブコマンドの詳細は `src/pathssl/data/README.md`．

## 取得元

| データ | 取得元 | 形 | 利用条件 |
|---|---|---|---|
| TCGA DX の一覧と臨床項目 | GDC API（`https://api.gdc.cancer.gov`） | JSON | 公開（open access．登録不要） |
| TCGA DX の画像 | NCI Imaging Data Commons（IDC）．索引は PyPI の `idc-index-data==24.2.2`（IDC v24） | DICOM WSI（`https://storage.googleapis.com/idc-open-data`） | 系列ごとの `license_short_name`．使う系列はすべて CC BY 3.0（`idc-index-data` 24.2.2 で確認） |
| IDC にないスライドの画像 | GDC（`https://api.gdc.cancer.gov/data/<file_id>`） | SVS | 公開（open access） |
| 組織とアーチファクトのマスク | GrandQC のマスク，Zenodo record 14041578（doi:10.5281/zenodo.14041578） | tar 36 本（PNG） | CC BY-NC-SA 4.0（非商用に限る） |

- GDC の TCGA の DX は 11,901 ファイル（GDC Data Release 46.0 で確認．すべて `access = open`）．SVS の合計 13,181,512,200,743 バイト．
- IDC から取る DICOM は，レベル 0 から最も粗いレベルまでの `VOLUME` のインスタンス．IDC にあるスライドで合計 13,387,639,954,884 バイト（11,762 枚）．
- `run` は IDC の DICOM を 1 ファイルずつ取り，応答の `x-goog-hash` の md5 と大きさを確かめてから置く．GDC の SVS は GDC の `md5sum` と照合する．
- マスクと GrandQC のコードは本リポジトリに含めない．

### GrandQC のマスク（Zenodo record 14041578）

36 本，合計 18,275,061,760 バイト．md5 は Zenodo の API（`https://zenodo.org/api/records/14041578`）の値．
`pathssl-data masks` は同じ一覧を API から取り，md5 を確かめてから展開する．

| ファイル | バイト | md5 |
|---|---|---|
| `ACC.tar` | 247,142,400 | `574dff145d6fc5418ea48c8e759b0ae1` |
| `BLCA.tar` | 846,592,000 | `05b06703eb33b775fcf48f087d087240` |
| `BRCA.tar` | 2,098,442,240 | `a9c2dc5a8d2c11baf32cd4f34420fae3` |
| `CESC.tar` | 215,244,800 | `7fea82ee95ad8516f96d90e593c3ab85` |
| `CHOL.tar` | 27,801,600 | `ee332c441ee04599828e83c8463905c8` |
| `COADREAD.tar` | 615,690,240 | `d7b6661618326a23890641080273270a` |
| `DLBC.tar` | 31,344,640 | `88acb22ae3fa371d9fcdc9646f9ae9c2` |
| `ESCA.tar` | 135,557,120 | `5b789f39df484d0d3d82ec60f2e85d86` |
| `GBM.tar` | 1,330,903,040 | `e2bda0e56bab1d79058625145d33c414` |
| `HNSC.tar` | 364,318,720 | `5a6468ef6215bd2d2ab64070b0afd6f5` |
| `KICH.tar` | 139,458,560 | `b5c671ffcce60f4fbe5e14b5edc08db5` |
| `KIRC.tar` | 555,100,160 | `a8ce1fe58e5c0b51b4884438990b9dae` |
| `KIRP.tar` | 351,436,800 | `7220c97757a537d22c20071a4c4fe857` |
| `LGG.tar` | 1,137,725,440 | `33c3f1380b267e51f4f5e3033d3af544` |
| `LIHC.tar` | 248,320,000 | `6fc5587cd72de15d66fb80c100236dc7` |
| `LUAD.tar` | 719,974,400 | `7521f9f07c64097fce34ac9dd82cc120` |
| `LUAD_2.tar` | 475,648,000 | `484ffc5f13f8da622423108e46c602d9` |
| `LUSC.tar` | 570,152,960 | `0d528bd5b23918784e843685031cba32` |
| `LUSC_2.tar` | 426,199,040 | `18abdb14a82d5254d0f4a644f4521b66` |
| `MESO.tar` | 156,477,440 | `58d95dd27aa86b9d3ecfc742d52db028` |
| `OV.tar` | 134,021,120 | `53b8bd8ac24f8bbf769bf2c5c539f321` |
| `PAAD.tar` | 233,226,240 | `dd2c3edc89829f76cf1eaa14f3cb4787` |
| `PCPG.tar` | 259,072,000 | `5ef4b42407739eaa50123170cb89cd2d` |
| `PRAD.tar` | 483,102,720 | `b42a1f46a89c0fcc9f2d7cb4b04a666a` |
| `RCC.tar` | 563,066,880 | `b279a9d95fd23f698e13bd2539de4104` |
| `SARC.tar` | 588,943,360 | `999489138cb188cee78644f4f29bb63e` |
| `SKCM.tar` | 707,706,880 | `039bc81f13874dcb62b21cb82358bb2e` |
| `STAD.tar` | 331,028,480 | `28941863c0eddec2c999ea6752c94883` |
| `TGCT.tar` | 520,417,280 | `d5d5eb24d8423b19e8075d7a6e9fe077` |
| `TGCT_2.tar` | 237,312,000 | `7afaaedd3876860d23761a37f1535a4a` |
| `THCA.tar` | 1,256,673,280 | `94969a1f4283570bf783b3ec74500c10` |
| `THCA_2.tar` | 603,330,560 | `fee542bb428d2fa01b79262547a12a91` |
| `THYM.tar` | 232,161,280 | `665ef64da7d8ec02ab17904236486849` |
| `UCEC.tar` | 1,230,786,560 | `edfdba8585e1ba5732554af2bdae04d3` |
| `UCS.tar` | 81,838,080 | `2a0fd35ef023f12504ae400828370e8e` |
| `UVM.tar` | 118,845,440 | `695b191ea48f8c598742a47d17ab1037` |

マスクの値: 1 組織，2〜6 アーチファクト（4 はペン），0・7 背景．マスクの MPP は 1.5 µm/px か 1.0 µm/px（スライドごとに，マスクの大きさから決める）．

## 必要な物

- Python 3.12 と本リポジトリ（`pip install -e .`）．OpenSlide は `openslide-python==1.4.6` と `openslide-bin==4.0.1.2`（IDC の DICOM を読む）．
- ネットワーク: GDC，IDC（Google Cloud Storage），Zenodo に HTTPS で出られること．認証は要らない．
- 容量の目安（全 32 プロジェクト，既定の設定）:

| 置き場 | 大きさ |
|---|---|
| マスクの tar（展開後は消してよい） | 18.3 GB |
| 展開したマスク | 約 18 GB |
| 取得中の生データ（`raw/`） | 1 バッチ 400 GB × 最大 2 バッチ（`batching.batch_bytes`，`batching.max_raw_batches`） |
| 取得を止める空きの下限 | 300 GB（`batching.min_free_bytes`） |
| シャード（`shards/`） | 約 1.79 TB（事前学習 1.60 TB，ホールドアウト 0.19 TB） |
| タイルの Parquet（`tiles/`），`plan/`，`qc/`，`meta/` | 合計 約 3 GB |

  シャードを書く場所と生データの場所は同じ作業ディレクトリ（`--work-dir`）の下．読み書きの速いローカルのディスクを使う．
- 時間の目安: 取得 13.5 TB（100 MB/s で約 37 時間），タイル化 約 35 時間（24 プロセス），シャードの書き出し 約 9 時間．

## 置き場所の形

例として，作業ディレクトリを `data/tcga`，マスクの置き場を `data/grandqc_masks` とする．

```
data/grandqc_masks/
  <tar の名前>.tar            取得した tar（展開後は消してよい）
  <プロジェクト>/...           展開したマスク（*_mask.png）
data/tcga/
  meta/        slides.parquet，idc_instances.parquet，masks_index.parquet，取得したキャッシュ
  plan/        候補の数え上げ，割り当て，選択
  state/       進み具合の印
  raw/  gdc/  work/            取得中の生データと一時出力（済むと消す）
  qc/          報告用の縮小画像とマスクの値
  shards/<split>/<magcode>/    tar シャード（split は pretrain か holdout，magcode は m025 m050 m100 m200）
  tiles/<split>/<magcode>/     タイルごとの Parquet
  slides.parquet               スライドごとの表
  reports/<名前>/              報告
  logs/
```

倍率のコードと目標の MPP: `m025` 0.25 µm/px（40x），`m050` 0.5 µm/px（20x），`m100` 1.0 µm/px（10x），`m200` 2.0 µm/px（5x）．

## 設定

レシピは `configs/data/tcga.yaml`．作業ディレクトリなどの環境に依存する値は CLI 引数（`--work-dir`，`--masks-dir`，`--publish-dir`，`--config`）か，
同じ場所の `configs/data/tcga.local.yaml`（`.gitignore` 済み）で与える．優先順位は CLI 引数 > `--config` > `tcga.local.yaml` > `tcga.yaml`．

例（`configs/data/tcga.local.yaml`）:

```yaml
paths:
  work_dir: data/tcga
  masks_dir: data/grandqc_masks
download:
  fstrim_cmd: ""        # 生データを消した後に実行する TRIM のコマンド（空なら実行しない）
```

学習に使ったデータは，マスクの位置合わせの判定に `tiling.mask_precision_min: 0.85` と `tiling.align.recall_min: 0.95` を設定して作った
（`tcga.yaml` の値．`null` にするとそれぞれの規則を使わない）．

主な値（`tcga.yaml`）:

| キー | 値 |
|---|---|
| `tiles.size` | 392 |
| `tiles.targets` | [0.25, 0.5, 1.0, 2.0] µm/px |
| `tiles.jpeg_quality`，`tiles.subsampling` | 90，4:2:0 |
| `tiles.min_tissue_frac` | 0.60（候補のマスクの組織の割合の下限） |
| `tiles.upsample_tolerance` | 1.10（MPP0 が目標 × 1.10 以下のときだけその倍率を作る） |
| `allocation.totals` | m025 5,000,000，m050 10,000,000，m100 5,000,000，m200 取れる分すべて |
| `holdout.fraction`，`holdout.min_patients` | 0.10，10（プロジェクトごとに患者単位） |
| `shards.target_bytes` | 1,000,000,000 |

## 手順

```bash
# 1. GrandQC のマスクを取得し，md5 を確かめて展開する（何度実行してもよい．済んだ tar は触らない）
pathssl-data masks --work-dir data/tcga --masks-dir data/grandqc_masks

# 2. スライドの一覧（GDC の一覧と臨床項目，SVS のヘッダ，IDC との対応，マスクとの照合，ホールドアウト）
pathssl-data manifest --work-dir data/tcga --masks-dir data/grandqc_masks

# 3. タイルの候補の数え上げ，倍率ごとの枚数の割り当て，スライド内の選択
pathssl-data plan --work-dir data/tcga --masks-dir data/grandqc_masks

# 4. 試運転（プロジェクトで層別に選んだ 40 枚．出力は data/tcga/pilot/）と報告
pathssl-data run --work-dir data/tcga --masks-dir data/grandqc_masks --pilot 40
pathssl-data report --work-dir data/tcga --pilot

# 5. IDC にないスライドの SVS を GDC から取る（対象が 0 枚なら何もしない）
pathssl-data gdc-download --work-dir data/tcga

# 6. 本番（取得，タイル化，シャードの書き出し．止まっても再実行すると続きから進む）
pathssl-data run --work-dir data/tcga --masks-dir data/grandqc_masks

# 7. 報告（件数，除外，大きさ，QC 画像．data/tcga/reports/final/）
pathssl-data report --work-dir data/tcga --name final
```

- 一部のプロジェクトだけで試すときは `manifest` と `plan` に `--projects TCGA-BRCA TCGA-LUAD` を付け，別の作業ディレクトリを使う
  （`plan` は別の集合で作った計画を上書きしない）．
- `run` の終了コード: 0 完了，1 失敗（`logs/run.log`），2 前提が足りない・設定の食い違い，3 GDC の SVS 待ち（5 を実行して再実行），
  4 取り直せるかもしれない除外が残っている（`--retry-failed` で取り直す），130 中断．
- タイル化の設定（`tiles.*`，`tiling.*`）は最初の `run` で記録され，変えて再実行すると止まる．意図した変更なら `--allow-recipe-change` を付ける．

## 出来上がる物

| 物 | 内容 |
|---|---|
| `shards/<split>/<magcode>/<split>-<magcode>-b<バッチ>-<連番>.tar` | USTAR．メンバーは `<slide_id>_<magcode>_<x>_<y>.jpg`（x，y はレベル 0 の左上）．1 本 約 1 GB |
| `tiles/<split>/<magcode>/b<バッチ>.parquet` | タイルごとの行（`key`，`shard`，`slide_id`，`patient_id`，`project`，`x`，`y`，`side0`，`level`，`mpp0`，`tissue_frac` など．行の順はシャードの中の順） |
| `slides.parquet` | 1 スライド 1 行（GDC の識別子，臨床項目，SVS のヘッダ，取得元，マスクの照合，`split`，除外の理由，タイル数） |

学習に使ったデータの件数（GDC Data Release 46.0，IDC v24，`report` の値）:

| split | スライド | 患者 | m025 | m050 | m100 | m200 |
|---|---|---|---|---|---|---|
| pretrain | 10,554 | 8,656 | 5,119,649 | 10,225,300 | 5,114,483 | 3,340,428 |
| holdout | 1,218 | 991 | 600,465 | 1,178,574 | 590,993 | 393,748 |

- 11,901 枚のうち，MPP のない 97 枚，マスクとの位置が合わない 25 枚，マスクに組織がない 4 枚を除き，組織が 60% 以上の候補がない 3 枚はタイルが 0 枚．
- Zenodo のマスクと照合できるスライドは 11,533 枚．上の表のうち 268 枚（タイル 635,146 枚．大半は TCGA-TGCT）は，
  Zenodo にマスクのないスライドに GrandQC（commit `002688d7`）を手元で実行して作ったマスクで処理した．
  本リポジトリの手順で作れるのは Zenodo のマスクのあるスライドだけで，その 11,504 枚からのタイルは 25,928,494 枚．
  `allocation.totals` は倍率ごとの総数なので，スライドが変わるとスライドごとの枚数も変わる．

## 学習と評価が読む物

`pathssl-train` と `pathssl-eval` は，設定の `paths.data_root` に上の作業ディレクトリ（`slides.parquet`，`shards/`）を，
`paths.reserved` に交差ブロックの患者の一覧（CSV．列 `patient_id`，`institution`，`project`，`n_slides`，`slide_ids`．
`slide_ids` はセミコロン区切り）を与える．交差ブロックのスライドは事前学習から除く．
施設名の対応表 `<data_root>/analysis/institution_map_v1.csv`（列 `institution_raw`，`institution`，`broker_bank_or_group`）があれば読み，無ければ施設名をそのまま使う．
学習に使った交差ブロックの一覧は `configs/data/reserved_patients.csv` にあり，`configs/train/base.yaml` の `paths.reserved` の既定になっている．

## 利用条件と謝辞

- TCGA: GDC の open access のデータ．論文などでは次の一文で謝辞を書く（NCI の推奨）:
  "The results shown here are in whole or part based upon data generated by the TCGA Research Network."
- IDC: 使った系列の `source_DOI`（TCGA の各コレクションの Zenodo のレコード）を引用し，IDC の論文を引用する
  （Fedorov et al., "National Cancer Institute Imaging Data Commons: Toward Transparency, Reproducibility, and Scalability in Imaging Artificial Intelligence", RadioGraphics 43(12):e230180, 2023, doi:10.1148/rg.230180）．
  引用の一覧は IDC の API（`POST https://api.imaging.datacommons.cancer.gov/v3/citations`）で作れる．
- GrandQC のマスク: CC BY-NC-SA 4.0．非商用に限る．論文を引用する
  （Weng et al., "GrandQC: A comprehensive solution to quality control problem in digital pathology", Nature Communications 15:10685, 2024, doi:10.1038/s41467-024-54769-y）．
  マスクから求めた値（`slides.parquet` のマスクの列，`tiles/*.parquet` の `tissue_frac`・`artifact_frac`・`background_frac`）を配るときも同じ条件になる．
  `pathssl-data publish` は小さなメタデータを写すときに，この出典と条件を書いた `NOTICE.md` を置く．
