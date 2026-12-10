# pathology-ssl

H&E 染色の病理画像で，Vision Transformer を自己教師あり学習によって乱数の重みから学習し，下流の課題で評価するコード．
TCGA の診断スライド 11,772 枚からタイル約 2,656 万枚を作り，評価用に分けた患者を除いて学習に使う．

- 学習の方法: DINOv2＋iBOT，I-JEPA，CAPI 型（クラスタリングの目標をマスクした位置で予測する学習）
- backbone: ViT-S/B/L，2 次元の RoPE，register，DeepSeekMoE 型の Mixture-of-Experts の FFN（細粒度の routed expert と shared expert）
- 学習の規模: ViT-S から ViT-L，最大 1000M サンプル（ViT-L，H100 × 4）．GPU ごとの枚数が不揃いのデータ並列，勾配の蓄積，再開
- 探索: CAPI 型の ViT-S を 50M サンプルずつ 307 本（プロトタイプの数，温度，隠し方と割合）
- 評価: 公開ベンチマーク 4 課題（eva），SegPath の 8 課題のセグメンテーション，TCGA の k 近傍，久留米大学の非公開データの 3 課題

## 主な結果

値はすべて凍結した encoder の特徴で測った．区間は 95% のブートストラップ区間（事前学習の乱数のばらつきは含まない）．
すべての値は [results/](results/) の CSV にある．課題と手順は [docs/eval.md](docs/eval.md)，詳しい表は [docs/results.md](docs/results.md)．

### 計算量をそろえた比較（CAPI 型と DINOv2＋iBOT）

1 サンプルあたりの学習の FLOPs を実測し（CAPI 型 ViT-S/14 37.94 G，DINOv2＋iBOT ViT-S/16 125.30 G），
CAPI 型のサンプル数を DINOv2＋iBOT の約 3.3 倍にして総 FLOPs をそろえた．CAPI 型は乱数を変えて 2 本学習した．

| 課題（指標） | DINOv2＋iBOT ViT-S 50M | CAPI 型 ViT-S 165M（2 本） | 部品を CAPI 型に揃えた DINOv2＋iBOT ViT-S 50M |
|---|---|---|---|
| SegPath 8 課題の平均（Dice） | 0.216 | 0.269 / 0.264 | 0.281 |
| 細胞核の種類（macro-F1，全ブロックのトークン）※ | 0.520 | 0.569 / 0.589 | 0.589 |
| 細胞核の数（正規化した MAE，低いほど良い）※ | 0.388 | 0.376 / 0.375 | 0.380 |
| Camelyon16（balanced accuracy，パッチの平均） | 0.748（CLS） | 0.787 / 0.780 | 0.789 |
| PANDA（balanced accuracy，パッチの平均） | 0.566（CLS） | 0.607 / 0.627 | 0.614 |
| PCam（balanced accuracy，パッチの平均） | 0.899（CLS） | 0.891 / 0.898 | 0.897 |
| 悪性リンパ腫の病型（正解率）※ | 0.843（CLS） | 0.855 / 0.848（パッチの平均） | 0.851（CLS） |

※ 久留米大学の非公開データ．

- 同じ計算量で，CAPI 型はパッチトークンで測る課題（SegPath，細胞核）で DINOv2＋iBOT を上回った．
- 右の列は，DINOv2＋iBOT の損失と最適化はそのままに，パッチ 14，2 次元の RoPE，register，プロトタイプ 1,024，4×4 の塊で 50% を隠す隠し方，Sinkhorn-Knopp を CAPI 型に揃えたもの．
  これだけで DINOv2＋iBOT は CAPI 型と同じ水準になった．パッチトークンの質を左右したのは，学習の目的より，これらの部品だった．
- 右の列は乱数 1 本で，パッチが細かいぶん 1 サンプルあたりの計算量は左の列より多い．部品ごとの寄与は分けていない．
- 画像全体の表現は CAPI 型が弱い．TCGA のがん種の k 近傍は DINOv2＋iBOT ViT-S の 0.432 に対し，CAPI 型は 0.190 だった（CAPI 型は CLS を学習しない）．

### 大きさを変えた学習と既存の基盤モデル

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

### CAPI 型の探索（ViT-S，各 50M サンプル，307 本）

プロトタイプの数，teacher の温度，teacher と student の温度の比，隠し方（6 通り）と隠す割合（20〜65%）を振った．
傾向は数十本の平均で述べる（同じ設定で乱数だけを変えた 3 本の差は，細胞核の種類の macro-F1 で最大 0.035）．

- teacher の温度は低いほど良い．細胞核の種類の平均は 0.449（0.03），0.440（0.06），0.421（0.12）（各 54 本）．
- プロトタイプは 1,024 個で足りる．6 つの評価のすべてで 1,024 個の平均が最も高く，4,096 個は上回らなかった．
- 見える位置から遠くを予測させる隠し方ほど，組織の課題が上がり，細胞核の種類がおおむね下がる．2×2 の塊で 35% から 4×4 の塊で 65% までの 6 通り（各 27 本）で，
  SegPath の平均は 0.195 から 0.207 へ上がり，細胞核の種類は 0.444 から 0.423 へ下がった．市松の隠し方は両方で最も低い（各 14 本）．
- CAPI の公開コードの設定そのままの学習（細胞核の種類 0.398）は，探索の 162 本の中央値（0.438）より低い．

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
