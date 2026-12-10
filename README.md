# pathology-ssl

H&E 染色の病理画像で，Vision Transformer を自己教師あり学習によって乱数の重みから学習し，下流の課題で評価するコード．
TCGA の診断スライド 11,772 枚からタイル約 2,656 万枚を作り，評価用に分けた患者を除いて学習に使う．

- 学習の方法: DINOv2＋iBOT，I-JEPA，CAPI 型（クラスタリングの目標をマスクした位置で予測する学習）
- backbone: ViT-S/B/L，2 次元の RoPE，register，DeepSeekMoE 型の Mixture-of-Experts の FFN（細粒度の routed expert と shared expert）
- 学習の規模: ViT-S から ViT-L，最大 1000M サンプル（ViT-L，H100 × 4）．GPU ごとの枚数が不揃いのデータ並列，勾配の蓄積，再開
- 探索: CAPI 型の ViT-S を 50M サンプルずつ 307 本（プロトタイプの数，温度，隠し方と割合）
- 評価: 公開ベンチマーク 4 課題（eva），SegPath の 8 課題のセグメンテーション，TCGA の k 近傍，久留米大学の非公開データの 3 課題

## 課題

病理の基盤モデルの多く（UNI，Virchow など）は，DINOv2 の構成（DINO 損失と iBOT 損失）で学習されている．この学習には，病理画像に対して次の 2 つの問題があると考える．

1. **マスクトークンによる入力の分布の違い．** iBOT 損失では，隠したパッチを学習するマスクトークンに置き換えて encoder に通す（融合型）．
   推論ではマスクトークンが現れないので，学習と推論で encoder の入力の分布が違い，encoder の容量の一部が推論で使わないマスクトークンの処理に割かれる．
   MAE（He et al., CVPR 2022）では，マスクトークンを encoder に入れない分離型にすると，ImageNet の線形分類の正解率が 59.6% から 73.5% に上がった．
2. **切り出しの間で要約を似せる損失．** DINO 損失は，同じタイルの大きい切り出しと小さい切り出しの CLS を同じにする．
   1 枚に 1 つの物体が写る一般の画像では妥当な仮定だが，病理のタイルは物体中心ではない．
   例えば悪性リンパ腫では，大型の悪性の細胞（centroblast）がある切り出しには写り，別の切り出しには写らないことがあり，2 つは診断の上で意味が違う．
   DINO 損失はこれらの要約を同じにするので，診断に要る情報を捨てうる．

CAPI（Darcet et al., TMLR 2025）は，どちらの問題も持たないマスク画像モデリングである．
student の encoder には見えるパッチだけを入れ，隠した位置の特徴は，マスクトークンを query とする cross-attention の predictor が予測する．
予測の目標は，画像全体を見た teacher のパッチトークンを Sinkhorn-Knopp でプロトタイプに割り当てたもの．切り出しの間で特徴を似せる損失と CLS を持たない．
本リポジトリでは CAPI 型の学習を病理画像に適用し，学習の計算量をそろえて DINOv2＋iBOT と比べた．

## 主な結果

値はすべて凍結した encoder の特徴で測った．
すべての値は [results/](results/) の CSV にある．課題と手順は [docs/eval.md](docs/eval.md)，詳しい表は [docs/results.md](docs/results.md)．

### 1. 温度と隠す割合の調整（ViT-S，各 50M サンプル）

CAPI の公開コードの設定（プロトタイプ 16,384 個，teacher の温度 τt 0.06，student の温度 τs 0.12，逆ブロックで 65% を隠す）のままでは，
CAPI 型は同じサンプル数の DINOv2＋iBOT に及ばなかった．温度，隠し方と隠す割合，プロトタイプの数を振った 307 本の探索から設定を選ぶと，DINOv2＋iBOT に迫った．
値は学習中の軽い評価（SegPath は 8 課題の平均）．

| 学習 | SegPath（Dice） | 細胞核の種類（macro-F1）※ | 本数 |
|---|---|---|---|
| DINOv2＋iBOT ViT-S/16 | 0.220 | 0.471 | 1 |
| CAPI 型，公開コードの設定 | 0.198 | 0.398 | 1 |
| CAPI 型，τt 0.03・τs 0.045，4×4 の塊で 50% を隠す | 0.221 | 0.457 | 乱数 3 本の平均 |
| CAPI 型，τt 0.03・τs 0.045，逆ブロックで 27.5% を隠す | 0.214 | 0.480 | 乱数 3 本の平均 |

※ 久留米大学の非公開データ．公開コードの設定は，予測する位置が隠した位置の 5% で，プロトタイプの長さを学習する．
下の 2 行はプロトタイプ 1,024 個（長さを 1 に固定），予測する位置は全位置の 20% で，乱数を変えて 3 本ずつ学習した設定のうちの 2 つ．

- teacher の温度は低いほど良い．細胞核の種類の平均は 0.449（τt 0.03），0.440（0.06），0.421（0.12），SegPath の平均は 0.208，0.204，0.194（各 54 本）．
  本実装ではプロトタイプの長さを 1 に固定しており，ロジットは cos 類似度を温度で割った値になる．病理のパッチは一般の画像より互いに似ていて類似度の差が小さいので，
  一般の画像向けの温度では割り当てが平らになりやすいと考える．
- 隠す割合を上げると SegPath が上がり，細胞核の種類はおおむね下がる．20% から 65% までの 7 通り（各 12 本）で，SegPath の平均は 0.197 から 0.208 へ上がり，
  細胞核の種類は 27.5% の 0.456 が最も高く，65% で 0.444 だった．市松の隠し方は両方で最も低い（各 14 本）．
- プロトタイプは 1,024 個で足りる．6 つの評価のすべてで 1,024 個の平均が最も高く，4,096 個は上回らなかった（各 54 本）．
- 同じ設定で乱数だけを変えた 3 本の差は，細胞核の種類の macro-F1 で最大 0.035．傾向は数十本の平均で述べた．

### 2. 計算量をそろえた比較（ViT-S）

1 サンプルあたりの学習の FLOPs を実測し（CAPI 型 ViT-S/14 37.94 G，DINOv2＋iBOT ViT-S/16 125.30 G），
CAPI 型のサンプル数を DINOv2＋iBOT の約 3.3 倍にして総 FLOPs をそろえた．CAPI 型は 1 の 3 行目の設定（τt 0.03・τs 0.045，4×4 の塊で 50%，プロトタイプ 1,024 個）．
DINOv2＋iBOT はパッチ 16 と学習する位置の埋め込み，CAPI 型はパッチ 14 と 2 次元の RoPE．

| 課題（指標） | DINOv2＋iBOT ViT-S/16 50M | CAPI 型 ViT-S/14 165M |
|---|---|---|
| **画像全体の特徴** | | |
| PCam（balanced accuracy） | **0.899** | 0.891 |
| CRC-100K（balanced accuracy） | 0.941 | **0.961** |
| Camelyon16（balanced accuracy） | 0.748 | **0.787** |
| PANDA（balanced accuracy） | 0.566 | **0.607** |
| 悪性リンパ腫の病型（正解率）※ | 0.843 | **0.855** |
| **パッチごとの特徴** | | |
| 細胞核の数（正規化した MAE，低いほど良い）※ | 0.388 | **0.376** |
| 細胞核の種類（macro-F1，線形）※ | 0.486 | **0.508** |
| 細胞核の種類（macro-F1，全ブロックのトークン）※ | 0.520 | **0.569** |
| SegPath 上皮（Dice） | 0.721 | **0.768** |
| SegPath 平滑筋（Dice） | 0.232 | **0.325** |
| SegPath 赤血球（Dice） | 0.407 | **0.428** |
| SegPath 白血球（Dice） | 0.199 | **0.272** |
| SegPath 骨髄系（Dice） | 0.003 | **0.025** |
| SegPath 形質細胞（Dice） | 0.060 | **0.127** |
| SegPath リンパ球（Dice） | 0.102 | **0.150** |
| SegPath 内皮（Dice） | 0.004 | **0.056** |

※ 久留米大学の非公開データ．画像全体の特徴は，DINOv2＋iBOT は CLS，CAPI 型はパッチトークンの平均．

- 同じ計算量で，CAPI 型は PCam を除くすべての課題で DINOv2＋iBOT を上回った．SegPath は 8 課題すべてで上回った．
- 学習の方法をまるごと入れ替えて比べたので，2 つの問題のどちらがどれだけ効いたかは分けていない．
- 画像全体の表現をそのまま近傍探索に使う場合は CAPI 型が弱い．TCGA のがん種の k 近傍は DINOv2＋iBOT の 0.432 に対し，CAPI 型は 0.190 だった（CAPI 型は CLS を学習しない）．

### 3. 大きさを変えた学習と既存の基盤モデル

| 課題（指標） | DINOv2＋iBOT ViT-B 100M | CAPI 型 ViT-B 330M | DINOv2＋iBOT ViT-L 1000M | UNI2-h | Virchow2 |
|---|---|---|---|---|---|
| SegPath 8 課題の平均（Dice） | 0.281 | 0.306 / 0.311 | 0.331 | 0.367 | 0.362 |
| 細胞核の種類（macro-F1，全ブロックのトークン）※ | 0.562 | 0.570 / 0.584 | 0.597 | 0.625 | 0.596 |
| 細胞核の数（正規化した MAE，低いほど良い）※ | 0.380 | 0.372 / 0.372 | 0.411 | 0.400 | 0.380 |
| 悪性リンパ腫の病型（正解率）※ | 0.858 | 0.863 / 0.859 | 0.874 | 0.888 | 0.897 |
| Camelyon16（balanced accuracy） | 0.813 | 0.818 / 0.797 | 0.842 | — | — |
| PANDA（balanced accuracy） | 0.619 | 0.613 / 0.614 | 0.645 | — | — |

※ 久留米大学の非公開データ．CAPI 型の画像全体の課題はパッチの平均の値．UNI2-h と Virchow2 は配布の重みを同じ手順で測った（公開ベンチマークは測っていない）．

- UNI2-h と Virchow2 は ViT-H/14 で，はるかに多くのスライドで学習されている．本リポジトリのモデルは TCGA だけで学習した．
- ViT-L 1000M は 1 本．221M サンプルで学習が崩れ，220M の時点から学習率を半分にして続けた．
- MoE 版の ViT-L（総パラメータ 630.6M，1 トークンあたり 303.4M）は，dense 版に対して Camelyon16 と PANDA で高く，ほかの課題で低かった（[docs/results.md](docs/results.md)）．

## 構成

```
src/pathssl/
  data/       TCGA のスライドの一覧，マスク，タイルの選択，シャードの作成（pathssl-data）
  backbone/   ViT と大きさのプリセット
  nn/         注意，RoPE，MoE の FFN などの部品
  masking/    隠し方
  ssl/        損失，ヘッド，predictor
  methods/    CAPI 型，DINOv2＋iBOT，I-JEPA
  train/      学習のループ，設定，チェックポイント（pathssl-train）
  eval/       学習中の軽い評価（pathssl-eval）
  bench/      公開ベンチマークと症例の分類（pathssl-bench）
  patch/      SegPath と細胞核のパッチトークンの評価
configs/      学習，データ，評価の設定（探索の設定を含む）
scripts/      探索の起動と集計
results/      本 README の値の CSV
tests/        試験（GPU なしで動く．TCGA の小さなデータを含む）
docs/         データの取得，学習，評価，結果
```

## セットアップ

Python 3.12 以上．

```bash
conda env create -f environments/environment.yml
conda activate pathssl
pip install -e ".[dev]"
```

GPU のない環境では，PyTorch の CPU 版を先に入れる．

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## 動かしてみる

`tests/fixtures/tcga_mini/` に TCGA の 4 がん種，8 スライドのタイル 64 枚が入っている．これで CPU 上の小さな学習を回せる．

```bash
PATHSSL_GOLDEN_TOLERANT=1 pytest   # 回帰の基準と PyTorch の版が違う環境では近さで比べる
pathssl-train run --config configs/train/base.yaml --config tests/fixtures/smoke/ca-smoke.yaml \
    --set paths.data_root=tests/fixtures/tcga_mini --run-dir runs/smoke-ca --device cpu
pathssl-train run --config configs/train/dino/base.yaml --config tests/fixtures/smoke/dino-smoke.yaml \
    --set paths.data_root=tests/fixtures/tcga_mini --run-dir runs/smoke-dino --device cpu
```

`PATHSSL_GOLDEN_TOLERANT=1` のときは，学習の回帰の基準に加えて評価の回帰の基準（`tests/golden/eval/`）も近さで比べる（浮動小数は許容の中で比べ，表・配列・ファイルのハッシュは比べない）．

## 文書

- [docs/data.md](docs/data.md): 事前学習のデータの取得と作成
- [docs/train.md](docs/train.md): 学習の設定，再開，探索の回し方
- [docs/eval.md](docs/eval.md): 評価のデータの取得と，各課題の手順
- [docs/results.md](docs/results.md): 結果の詳しい表

## 謝辞とライセンス

The results shown here are in whole or part based upon data generated by the TCGA Research Network.

- コード: MIT（[LICENSE](LICENSE)）．第三者の著作物の表示は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)．
- `pathssl-data` が作るデータのうち，GrandQC のマスクから作った画像と列は CC BY-NC-SA 4.0．
- 評価のデータと比べるモデルの重みの利用条件は [docs/eval.md](docs/eval.md)．
