# pathssl.data

TCGA の FFPE 診断スライド（DX）を 392 px の JPEG タイルにし，WebDataset 形式のシャードと Parquet のメタデータにまとめる．

```bash
pathssl-data <サブコマンド> [引数]
```

`python -m pathssl.data <サブコマンド> [引数]` でも同じ．

| サブコマンド | 内容 |
|---|---|
| `manifest` | スライド一覧（GDC のメタデータ，SVS ヘッダ，IDC との対応，マスク，分割）を作る |
| `masks` | GrandQC マスクの取得・検証・展開 |
| `plan` | 候補タイルの組織割合，枚数の割り当て，選択 |
| `run` | 取得・タイル化・シャード書き出し |
| `gdc-download` | IDC にないスライドの SVS を GDC から取得 |
| `idc-download` | 一覧のスライドの DICOM を IDC から取得 |
| `report` | 件数・失敗・QC 画像の報告 |
| `publish` | 小さなメタデータの公開用コピー |

## パッケージの構成

| サブパッケージ | 内容 |
|---|---|
| `core` | 共通の道具（設定，出力先のレイアウト，HTTP，原子的な書き込み，ログ，進捗，ハッシュ，表の整形，メモリの返却） |
| `sources` | 外部のデータ源（GDC，IDC）と，そこからの取得 |
| `masks` | GrandQC のマスク（取得・展開・索引，スライドとの照合，座標の対応） |
| `slides` | スライド一覧（`slides.parquet`）の作成・更新と，スライドの指定 |
| `shards` | tar の書き出しと，シャードへの書き出し・検査 |
| `tiles` | 候補の格子と枚数の割り当て・選択，スライドの読み込み，マスクの位置合わせ，JPEG への書き出し |
| `pipeline` | `run` の本体（設定，バッチの計画，印，プロセスプール，進捗） |
| `reporting` | 報告の作成と，公開用メタデータのコピー |
| `commands` | サブコマンド（引数を読んで，下の層を呼ぶ） |

表は下の層から順に並べてあり，各サブパッケージは表でそれより上のサブパッケージだけを使う．`commands` の各モジュールは，共通の `common` のほかの `commands` のモジュールを使わない．

## データ源

- GDC（`api.gdc.cancer.gov`）: TCGA の公開 DX（Diagnostic Slide，SVS）の一覧と臨床項目．SVS の先頭だけを Range 要求で読み，幅・高さ・MPP を得る．
- IDC（NCI Imaging Data Commons）v24（索引は idc-index-data 24.2.2）: 同じスライドの DICOM WSI．レベル 0 は通常 SVS とビット列が同一．
  IDC は TCGA のスライドのコレクションを CC BY 3.0 としている．
  レベル 0 の大きさが SVS ヘッダと違うものは `dims_mismatch` で除外する．
  索引は PyPI の `idc-index-data`（`idc_index.parquet`）と，同じ版の GitHub リリースの資産（`sm_index.parquet`，`sm_instance_index.parquet`）．
- GrandQC の組織・アーチファクトマスク（Weng et al., Nature Communications 15, 10685 (2024)，doi:10.1038/s41467-024-54769-y）．
  Zenodo（doi:10.5281/zenodo.14041578）で CC BY-NC-SA 4.0（非商用に限る）として公開されている．マスクも GrandQC のコードも本リポジトリには含めない．

## 設定とパス

- レシピ: `configs/data/tcga.yaml`（タイルの大きさ，目標 MPP，割り当て，ホールドアウト，バッチ，取得の並列数など）．
- 実行環境に依存する値（作業ディレクトリ，マスクの置き場，TRIM コマンドなど）は CLI 引数（`--work-dir`，`--masks-dir`，`--publish-dir`，`--config`）か，
  レシピと同じ場所の `tcga.local.yaml`（`paths`，`download.fstrim_cmd`）で与える．優先順位は CLI 引数 > `--config` で足した YAML > `tcga.local.yaml` > `tcga.yaml`．

作業ディレクトリ（`--work-dir`）の下:

```
meta/      slides.parquet, idc_instances.parquet, summary.txt, manifest.json, 各種キャッシュ
plan/      候補の数え上げ・割り当て・選択（scan/，selected/，caps.json，summary.parquet）
state/     マーカー（slides/: スライドごとの結果，dl/: 取得，batch/: バッチの段階，batches.json: バッチの計画，run.lock）
raw/       取得中の生データ（バッチごと．後始末で消す）
gdc/       gdc-download で取った SVS（処理が済むと消す）
work/      スライドごとの一時出力（シャードを検証した後に消す）
qc/        スライドのサムネイルとマスクの値（報告の重ね合わせ用）
shards/<split>/<magcode>/   tar シャード
tiles/<split>/<magcode>/    タイルの Parquet
slides.parquet              スライドごとの表（マニフェスト + 実行の結果）
logs/      サブコマンドごとのログ，progress.json
reports/<名前>/             報告
pilot/     試運転の出力（上の raw 以下と同じ構成）
```

## manifest

```bash
pathssl-data manifest --work-dir <dir> --masks-dir <dir> [--projects TCGA-BRCA LUAD ...]
pathssl-data manifest --work-dir <dir> --masks-dir <dir> --refresh-masks   # 通信せず，マスクの検査と除外理由だけ更新
pathssl-data manifest --work-dir <dir> --refresh-gdc                       # GDC の一覧を取り直す
```

1. GDC の一覧と臨床項目（`meta/gdc_query.json.gz` にキャッシュ）．組織型は，最初に欠損でない `primary_diagnosis`．
   施設は `tissue_source_site.name`，なければ GDC の TSS コード表．
2. SVS ヘッダ（`meta/svs_headers.jsonl` にキャッシュ．取得済みは読み直さない）．TIFF（古典・BigTIFF，どちらのバイト順も）の先頭の IFD から
   幅・高さ・圧縮方式と，Aperio の説明文の `MPP`・`AppMag`・`ScanScope ID`・`Date` だけを取る．倍率は AppMag ではなく MPP で決める．
3. IDC のシリーズとの対応（スライドのバーコード = `ContainerIdentifier`）．同じバーコードに複数あれば，レベル 0 の大きさが SVS と一致する 1 つを選ぶ．
   IDC にないスライドは GDC の SVS から取る（`source = gdc`）．取得するのは `VOLUME` のインスタンスだけ．
4. マスクの照合（`pathssl.data.masks.match`）．マスクの名前は配布物ごとに違う: `<バーコード>.<UUID>.svs`（UUID の大文字小文字は不揃い．
   先頭の `_` や `(1)` が付くもの，UUID のないもの，バーコードの前に接頭辞が付くものがある），`<患者 ID>.svs`・`<患者 ID> (1).svs`・`<患者 ID>-0.svs`（患者 ID だけ）．
   名前の完全一致，名前に含まれるバーコード，患者 ID だけの名前の順に探す．患者 ID だけの名前は，マスクの大きさがスライドのレベル 0 の大きさに合うものだけを割り当て，
   複数のマスクや複数のスライドが当てはまるときは割り当てない（`ambiguous`）．
   マスクの大きさは `レベル 0 の大きさ × MPP0 / マスクの MPP` に近く（差は 0.1% 未満），マスクの MPP は 1.5 µm/px か 1.0 µm/px
   （スライドごとに大きさが合う方を `mask_mpp` に記録する）．
5. 患者単位のホールドアウト．プロジェクトごとに患者の 10%（四捨五入，最低 10 人）を `sha256(ソルト|患者 ID)` の昇順で選ぶ．
   患者の集合は GDC の一覧の全 DX スライドから決めるので，除外の状況が変わっても結果は変わらない．

### slides.parquet

1 スライド 1 行．列は `pathssl.data.slides.manifest.SLIDE_COLUMNS`．主なもの:

| 列 | 内容 |
|---|---|
| `slide_id`，`slide_barcode`，`patient_id`，`project`，`file_name`，`file_size`，`md5sum` | GDC の識別子とファイル |
| `sample_type_code`，`sample_type`，`tss_code`，`institution`，`histology`，`organ_of_origin`，`age_at_diagnosis_days`，`race` | 臨床項目 |
| `width`，`height`，`mpp`，`app_mag`，`compression`，`scanscope_id`，`scan_date` | SVS ヘッダ（レベル 0） |
| `source`，`idc_series_uid`，`idc_series_uuid`，`idc_width`，`idc_height`，`idc_dims_match`，`download_bytes` | 取得元と取得量 |
| `mask_status`，`mask_file`，`mask_match`，`mask_width`，`mask_height`，`mask_mpp` | マスク（`mask_file` はマスクの置き場からの相対パス．`mask_mpp` は 1.5 か 1.0 µm/px で，マスクの座標 ≈ レベル 0 の座標 × `mpp` / `mask_mpp`．正確な対応は plan の節） |
| `split`，`exclude_reason`，`included` | 分割と除外 |

`exclude_reason`（複数に当たるときは先のもの）: `header_failed`（SVS ヘッダを読めない），`no_mpp`，`idc_ambiguous`，
`dims_mismatch`（IDC のレベル 0 の大きさが SVS ヘッダと違う），`no_mask`（マスクがない，展開途中），`mask_ambiguous`（患者 ID だけの名前で，大きさの合うマスクが複数あって割り当てを決められない），`mask_mismatch`（マスクの大きさが理論値から外れる）．
転移・正常組織のスライドは除外しない．

`idc_instances.parquet` は IDC から取るスライドの DICOM インスタンス（`url`，`instance_size`，`kind`，`download`）．

## masks

```bash
pathssl-data masks --work-dir <dir> --masks-dir <dir> [--only BRCA LUAD_2] [--no-download] [--verify] [--no-refresh]
```

GrandQC のマスクを取得・検証・展開し，`meta/slides.parquet` のマスクの照合を更新する．何度実行してもよく，済んでいるものは触らない．

1. Zenodo のレコードの tar 一覧（名前・大きさ・md5）を取る（`meta/zenodo_record.json` に保存して使い回す）．
2. 手元にない tar を Range 要求の並列（既定 24 接続，32 MiB ずつ）で取る．`.<tar>.part` に書き，完了した範囲を `.<tar>.part.json` に残すので，止まっても続きから取れる．
   全部揃ったら md5 を確かめ，合えば置き換えて `.md5ok_<tar>` を作る．
3. 展開は 1 ファイルずつ `.part` に書いて置き換える．大きさの合うファイルは書き直さず，欠けたもの・途中で切れたものだけ書く．全部揃ったら `.extracted_<tar>` を作る．
   絶対パス・`..`・隠しファイルになるメンバーは展開しない．
4. `*_mask.png` を数え上げて `meta/masks_index.parquet`（`svs_name` → `rel`，幅・高さ，`usable`，バイト数）を書く．
5. `meta/slides.parquet` があれば，マスクの照合と除外理由を更新する（通信なし．`manifest --refresh-masks` と同じ）．
6. tar の状態，プロジェクトごとのマスクの網羅（大きさの照合の後），割り当てたマスクの大きさがパッチ格子の式（`plan` の節）と 1 px まで一致する枚数を `meta/masks_summary.txt` に書く．

置き場（`--masks-dir`）をロックして二重起動を防ぐ．印のない tar が直近 120 秒以内に書き込まれているときは，別の取得の途中とみなして触らない．
終了コードは，選んだ tar がすべて展開済み（`--no-extract` のときは検証済み）なら 0，そうでなければ 1．

## plan

```bash
pathssl-data plan --work-dir <dir> --masks-dir <dir> [--projects TCGA-BRCA LUAD ...] [--workers 24] [--rescan] [--no-scan] [--allow-failures] [--force]
```

`meta/slides.parquet` の対象のスライド（`included`）について，タイルの候補を数え，倍率ごとの枚数の割り当てとスライド内の選択を決める．
`--projects` で絞ると上限も絞った集合で決まる．既にある計画（`caps.json`）が別の集合のものなら上書きを断る（`--force` で上書き）ので，絞った試運転は別の作業ディレクトリに書く．何度実行してもよく，数え上げの済んだスライドは設定が同じなら読み直さない．同じ集合の再実行では，対象から外れたスライドの `selected/` のファイルを消す．

候補（`tiles.targets` の目標 MPP ごと）:

- 一辺 `side0 = タイル × 目標 / mpp0`（レベル 0 の px，実数）の正方形を，`x_i = round(i × side0)`（`x_i + side0 <= 幅`，y も同じ）に敷く．
- `mpp0 > 目標 × tiles.upsample_tolerance` のスライドには，その倍率を作らない（拡大しない）．
- 組織の割合 = 候補の足跡 `[round(x × r), round((x + side0) × r))`（マスクの座標，y も同じ）の中の，値 1 の画素の割合．
  アーチファクト（値 2〜6）と背景（値 0・7，マスクの外）の割合も記録する．`tiles.min_tissue_frac` 以上のものが候補．

マスクの座標（`pathssl.data.masks.geometry`）: マスクは 512 × 512 px のパッチごとに作られ，1 パッチはレベル 0 の `p × p` px（`p = int(マスクの MPP / mpp0 × 512)`）に当たる．
左上から完全なパッチだけが処理され，右と下に残る端数は値 0 の余白になる．マスクの大きさは `n × 512 + int((幅 − n × p) × mpp0 / マスクの MPP)`（`n = 幅 // p`）で，
確かめたすべてのスライドで 1 px も違わない．よって倍率 `r` は `mpp0 / マスクの MPP` ではなく `512 / p`（`p` の切り捨てのぶん最大 0.1% 大きい）で，
実際のスライド画像との重ね合わせでもこの倍率で一致度が最大になる．マスクの大きさが式に合わないスライドだけ `mpp0 / マスクの MPP` を使う（`masks.geometry: nominal` なら全部）．
余白（値 0）は組織ではないので，そこにかかる候補は組織の割合が下がって落ちる．

割り当て（倍率ごと．`allocation.totals` の総数．`null` は取れる分すべて）:

1. 事前学習のスライドの候補数 `n_s` から，`Σ min(n_s, c) <= 総数` を満たす最大の整数 `c` を二分探索で求める．候補の合計が総数に届かなければ上限はなし（`caps.json` の `cap` が `null`）で全部取る（不足は `shortfall`）．
2. 各スライドに `min(n_s, c)` 枚．余り（総数 − Σ min(n_s, c)）は，`n_s > c` のスライドに `sha256(余りの種|倍率コード|slide_id)` の昇順で 1 枚ずつ．
3. ホールドアウトのスライドにも同じ `c` を使う（余りは配らない．上限なしなら全部取る）．

選択: スライドごと・倍率ごとに，候補から一様に非復元で選ぶ．乱数は `sha256(選択の種|slide_id|倍率コード)` から作る PCG64 で，候補ごとのキー（生の 64 bit）の小さい順に先頭から取る．
枚数が増えても先に選ばれたものは変わらず，プロセス数や実行順に依らない．

`<work-dir>/plan` の中:

| ファイル | 内容 |
|---|---|
| `scan/<slide_id>.npz` | 数え上げの結果（候補ごとの組織・アーチファクトの画素数，格子，マスクの座標の決め方）．設定や入力が変わると数え直す |
| `selected/<slide_id>.parquet` | 選んだタイル．`magcode`，`target_mpp`，`x`，`y`（レベル 0 の左上），`side0`，`ix`，`iy`，`tissue_px`，`artifact_px`，`area_px`，`tissue_frac`，`artifact_frac`，`background_frac`．`(magcode, iy, ix)` の順 |
| `caps.json` | 倍率ごとの総数・上限 `c`・余り・不足と，事前学習・ホールドアウトの枚数，設定 |
| `summary.parquet` | 1 スライド 1 行．倍率ごとの `avail_*`（作れるか），`n_grid_*`（格子の数），`n_cand_*`（候補の数），`n_sel_*`（選んだ数），マスクの座標，所要時間・メモリ |
| `summary.txt` | 人が読む要約 |

Python からは `pathssl.data.tiles.plan.load_selected(ws, slide_id)`（選んだタイル），`load_caps(ws)`（`caps.json`）で読める．

数え上げは 1 マスクを 1 プロセスが読む（`--workers`，既定は `plan.workers`）．マスクは最大で 1e9 画素を超えるので，画素数の配列は全体の大きさでは作らず，
足跡の行の境目の行までの列ごとの画素数（`uint8` の指示配列の列和）を累積し，候補ごとの数は列方向の累積和の差で求める．
数え上げに失敗したスライドがあると割り当てには進まない（`--allow-failures` で候補 0 として進める）．

## run

```bash
pathssl-data run --work-dir <dir> --masks-dir <dir> --pilot 40   # 試運転（<dir>/pilot に同じ構成で出す）
pathssl-data run --work-dir <dir> --masks-dir <dir>              # 全スライド．止まっても，再実行すると続きから進む
pathssl-data run --work-dir <dir> --masks-dir <dir> --dry-run    # バッチの計画だけ表示する
```

前提は manifest・masks・plan が済んでいること．試運転はプロジェクトで層別に決定的に選んだ N 枚（プロジェクト数以上なら各プロジェクトに 1 枚以上）を処理し，
plan が全スライドで決めた上限をそのまま使うので，スライドごとの振る舞いは本番と同じ．出力は別で，本番は使い回さない．

**バッチ．** 対象のスライドを `sha256(ソルト|slide_id)` の順に並べ（どのバッチにも各プロジェクトが混ざる），取得バイト数の累積が `batching.batch_bytes` を超える手前で切る．
IDC から取るスライドが先で，GDC から取るスライドは最後のバッチ．計画は初回に `state/batches.json` に保存し，スライドの集合・設定・plan の結果が変わっていたら止まる．
バッチは `downloaded → tiled → sharded → done` の順に進み，段階ごとに `state/batch/` に印を付ける．再実行は印のある所から続け，タイル化はスライドの印（`state/slides/`）を見て済んだものを飛ばす．
再実行の開始時に，`tiled` の印があって `sharded` の印がないバッチで，スライドの一時出力（`work/tiles/b<バッチ>/<slide_id>/`）が消えているものは，そのスライドの印とバッチの `tiled` の印を消して，
タイル化からやり直す（生データが消えていれば取得から）．シャードを書く段階も，一時出力のないスライドを名指しして止まる．

**設定の固定．** タイル化と位置合わせの設定（`tiles.size`・`jpeg_quality`・`subsampling`・`level_slack`，`tiling.max_failed_tile_frac`・`mask_iou_min`・`mask_precision_min`・`align.*`，`masks.geometry`）は，
計画を作ったときのものを `state/batches.json` の `recipe`（と `recipe_sha256`，OpenSlide・Pillow の版 `versions`）に記録する．再開のときに違っていたら，変わった項目を挙げて止まる（終了コード 2）．
意図した変更なら `--allow-recipe-change` を付けて再実行する（警告を出し，新しい設定を `recipe_history` に足す．以後のバッチだけ出力の中身が変わる）．ライブラリの版の違いは警告だけ．
バッチの `tiled`・`sharded` の印とスライドの印には，そのときの `recipe`・`recipe_sha256`・版を残し，`slides.parquet` の `recipe_sha256` で，どの設定で処理したスライドかが分かる．
設定を変えてから `--retry-reason` で取り直すとき（位置合わせの基準を変えて `mask_misaligned` を取り直すなど）も，`--allow-recipe-change` が要る．
例: `tiling.align.recall_min` を設定して，`pathssl-data run --work-dir <dir> --masks-dir <dir> --retry-reason mask_misaligned --allow-recipe-change`．
取り直したスライドだけが新しい recipe で処理され，以前に処理したスライドの出力と印は変わらない（取り直して通ったスライドの，除外のときの `reports/misaligned/` の PNG は消さない．
`align_rule` が `recall` のスライドは，この PNG でマスクの位置を目で確かめられる）．
`--retry-reason` は，指定した理由で除外されているスライドを，付けた実行のたびに新しいバッチに移して取り直す（設定が同じなら，同じ理由でまた除外される）ので，設定を変えた後の 1 度だけ付ける．
`tiling.align.recall_min` が `null` の間は，recall の規則の 3 項目（`recall_min`・`recall_precision_floor`・`recall_max_mask_frac`）は recipe に載らない（規則を足す前の recipe と同じ）．
計画の作成と設定の記録（`batches.json` への書き込み）は，`state/run.lock` を取ってから行う（別の run が動いている間は，計画に触れずに終了コード 2 で断る）．

**取得．** 別スレッドが 1 バッチ先まで取る．IDC の DICOM は 1 ファイル 1 接続（`idc.streams`）で `.part` に書き，大きさと md5（応答の `x-goog-hash`）を確かめてから置き換える．
ディスク上の生データが `batching.max_raw_batches` に達するか，空きが `batching.min_free_bytes` を下回る間は，次のバッチの取得を始めない．
取得に失敗したスライドのうち，取り直せば直るかもしれないもの（通信の失敗・タイムアウト・5xx など）は，バッチの最初の取得のあと，`download.pass_wait_s`（既定 5・15・45 分）をあけて
`download.slide_passes`（既定 3）回まで取り直す（ネットワークや取得元の障害の間に当たったスライドが，全部除外されないように）．取り直しの後も残る失敗は `download_failed` で除外して進む
（404 のような取り直しても無駄なものは取り直さない）．取り直しの後も失敗が残るスライドがバッチの `download.max_failed_frac`（既定 5%．小さなバッチでも 1 枚まで許す）を超えたら，
`downloaded` の印を書かずに止まる（終了コード 1）．直ったら再実行すると，このバッチの失敗した分から取り直す．
GDC から取るスライドは `gdc-download` の後に最後のバッチで処理する（SVS が揃っていなければ終了コード 3）．

**タイル化．** プロセスプールでスライド 1 枚を 1 プロセスが処理する．

1. 開いて，レベル 0 の大きさを SVS ヘッダと照合する（違えば `dims_mismatch`）．
2. 色．OpenSlide 4.0.1 の DICOM は，JPEG 2000 で `PhotometricInterpretation` が `YBR_ICT` のスライド（Aperio の JPEG 2000 YCC）の成分を変換せずに RGB として返す
   （背景が (244, 127, 127) になる）．GDC の SVS（Aperio ドライバ）と画素を突き合わせると，変換しなければ平均 59 階調ずれ，YCbCr → RGB に直すと 0.4 階調に収まる．
   `YBR_ICT` のときだけ直す（`RGB` の JPEG・JPEG 2000 は SVS と一致する）．検査用の画像で R-G・G-B の相関（正しい H&E は 0.85 以上）と背景の色を見て，
   取り違えがあれば `color_check_failed`，対応していない形式は `unsupported_color` で除外する．
3. マスクの位置合わせ．検査用の画像（長辺 1000 px 以上の最も粗いレベル）から求めた組織と，GrandQC の非背景（値 1〜6）を，`pathssl.data.masks.geometry` の倍率で同じ格子に写して IoU を求める
   （マスクが処理しなかった右と下の余白は比べない）．画像の組織は 3 通り: `sat`（HSV の彩度の大津の二値化 + 3×3 の開閉），`hue`（色相がピンク〜紫の画素に絞り，
   そのしきい値も決め直す．青・緑のペンのインクを外す），`loose`（`hue` のしきい値を半分にする．薄い染色）．大きい IoU を採り，基準未満のときだけペン（値 4）を除いたマスクでも比べる．
   `tiling.mask_iou_min`（0.5）未満なら `mask_misaligned` で除外して，並べた PNG を `reports/misaligned/` に残す．マスクの非背景がほぼ無ければ `mask_empty`．
   IoU・precision（マスクの非背景のうち画像の組織に載る割合）・recall（画像の組織のうちマスクが覆う割合）はすべてのスライドで記録する．位置は合っているのにマスクが組織の一部しか覆っていないと IoU は低くなるので，
   `tiling.mask_precision_min`（`configs/data/tcga.yaml` の既定 0.85．`null` で無効）は，IoU が基準未満でも precision がそれ以上なら通す．
   逆に，画像の組織の検出が脂肪や薄い染色を取りこぼしていると，マスクが組織を覆っていても precision と IoU は低くなる．このとき画像の組織はほぼ全部がマスクに覆われる（recall が高い）．
   `tiling.align.recall_min`（`configs/data/tcga.yaml` の既定 0.95．`null` で無効）は，IoU が基準未満で `mask_precision_min` でも通らないスライドのうち，recall がそれ以上で，
   precision が `tiling.align.recall_precision_floor`（既定 0.03）以上，マスクの非背景が検査の範囲（マスクが処理した領域）の `tiling.align.recall_max_mask_frac`（既定 0.80）以下のものを通す．
   この規則が確かめるのは，マスクが画像の組織を覆っていることだけ．大きくずれたマスクは画像の組織を覆わないので recall が低い．recall は検査の範囲の大半を非背景にしたマスクでも高くなるので，
   precision の下限とマスクの割合の上限でそのようなマスクを外す．画像の組織が小さくマスクがそれより広いスライドでは，別のスライドのマスクや少しずれたマスクでも recall が高くなり，通ることがある．
   マスクが覆う範囲のうち画像の組織でない部分が，組織かガラスかは確かめない．
   判定は `iou`（IoU が `tiling.mask_iou_min` 以上），`precision`（`mask_precision_min` があり，precision がそれ以上で，マスクの非背景が検査の範囲の 1% 以上），`recall` の順に当てはめ，
   最初に当たったものを `align_rule` に記録する（どれにも当たらなければ `mask_misaligned`）．recall の規則は通すものを足すだけで，ほかの規則で通るスライドの結果は変わらない．
4. 倍率ごとに，plan が選んだ候補を読む．レベルは `mpp0 × 縮小率 <= 目標` を満たす最も粗いもの（なければレベル 0．`tiles.level_slack` を 1 より大きくすると，わずかに粗いレベルも許す）．
   `read_region` でレベル 0 の位置から `ceil(side0 / 縮小率)` px 四方を読み，RGBA を白に重ねて RGB にし，候補の足跡だけを LANCZOS で 392 px にする（等倍なら縮めない）．
   JPEG は品質 90，クロマ 4:2:0．読めないタイルがあればハンドルを開き直して 1 度だけ再試行し，スライドの `tiling.max_failed_tile_frac` を超えたら `tile_failed`．
5. `work/` に `<magcode>.tar` と `tiles.parquet`（タイルごとの行と tar の中の位置）を書き，最後に `state/slides/<slide_id>.json`（結果）を書く．

**レベル k > 0 から読むときの位置のずれ．** OpenSlide は，レベル 0 の位置をそのレベルの縮小率 `ds`（幅の比と高さの比の平均）で割って，読む位置を決める．
レベルの大きさを切り捨て（`幅 // k`）で作ったスライドで，内容がちょうど k 分の 1 の縮小なら，`ds` は k よりわずかに大きい（例: 8189 × 6141 でレベル 1 が 2047 × 1535 なら `ds = 4.000570`）．
そのぶん，タイルの内容は記録した位置 `(x, y)` より，`x × (1/k − 1/ds)` レベル k px だけ左（y は上）へずれる（右端・下端ほど大きい）．幅と高さを k で割った余りがどちらも k − 1 のときが最大で，
右端でも `(k − 1) / (2k) × (1 + 幅 / 高さ)` px（正方形に近いスライドで 1 px 弱）にとどまる．レベル 0 から読むタイル（縮小率 1）にはこのずれはない．
読む位置は補正せず，`x`，`y` はレベル 0 の位置のまま記録している．

ワーカーが落ちたときは，落ちる前に終わっていたスライドを数えてから，残りを新しいプールでやり直す（`tiling.pool_retries` 回）．それでも落ちるなら，落ちたとき実行中だった可能性のある
スライド（ワーカー数 + 1 枚まで）だけを 1 枚ずつ別のプールで試して，落とすスライドを `tile_crashed` で除外し，残りはやり直しの回数を数え直して並列のまま進める．
スライド 1 枚の処理が `tiling.job_timeout_s`（既定 3600 秒．`null` か 0 で無効）を超えて終わらなければ，プールを止めてそのスライドを `tile_timeout` で除外する．
スライドが 1 枚も終わらないまま 10 分たつと，実行中のスライドとその経過時間をログに記録し，`progress.json` を更新する．

**中断．** Ctrl-C（SIGINT）に加えて SIGTERM・SIGHUP も中断として扱い（終了コード 130），ワーカーと先読みのスレッドを止めて終わる（`nohup` が無視にした SIGHUP にはハンドラを入れない．端末を閉じても動き続ける）．
本体が `kill -9` や OOM で突然死んでも，ワーカーは本体と同時に止まる（Linux の `PR_SET_PDEATHSIG`．プールを作ったスレッドが終わったときに働くので，プールは本体のスレッドから作る）．
ワーカーは `state/workers.lock` の共有ロックを持ち，再起動した run は，前回のワーカーが全員終わるまで（最大 10 分）待ってからタイル化を始める．

**シャード．** バッチ・split・倍率ごとに，タイルを `(slide_id, y, x)` の順に並べ，`sha256(shards.shuffle_salt|バッチ|split|magcode)` の PCG64 の生の 64 bit で並べ替える（全スライドが混ざる．
処理した順に依らない）．合計の大きさを `shards.target_bytes` で割った数に等分して，`shards/<split>/<magcode>/<split>-<magcode>-b<バッチ>-<連番>.tar` に書く．
tar は USTAR（`mtime` 0，`uid`/`gid` 0，`mode` 0644）で，メンバーは `<key>.jpg`，`key = <slide_id>_<magcode>_<x>_<y>`（x，y はレベル 0 の左上）．
`.part` に書いて WebDataset で読み戻し（件数・キー・順序・大きさ・CRC32，数枚は復号），合えば置き換える．`tiles/<split>/<magcode>/b<バッチ>.parquet` の列は
`key, shard, split, magcode, target_mpp, slide_id, slide_barcode, patient_id, project, x, y, side0, level, level_mpp, mpp0, tissue_frac, artifact_frac, background_frac, jpeg_bytes`（行の順がシャードの中の順）．

**後始末．** シャードを検証した後に，生データと一時出力を消し，`download.fstrim_cmd`（空なら何もしない．開始時に解釈し，解釈できなければ終了コード 2）を実行して結果を記録する（TRIM の失敗は続ける）．

**記録．** `logs/run.log`，`logs/progress.json`（バッチ・スライド・取得量・速度・残り時間），対象のスライドのうちタイル化か除外が決まった割合が 25・50・75・100% を超えたときの `MILESTONE` の行．
`slides.parquet` はマニフェストの列に，`batch`，`run_status`（`tiled`・`excluded`・`pending`・`not_run`），`run_reason`，`run_error`，`recipe_sha256`，`align_iou`，`align_iou_sat`・`align_iou_hue`・`align_iou_loose`・`align_iou_nopen`・`align_variant`，
`align_precision`・`align_recall`，`align_img_frac`・`align_mask_frac`（検査の範囲のうち，画像の組織・マスクの非背景が占める割合），`align_rule`，`n_levels`，`opened_width`・`opened_height`，
倍率ごとの `n_planned_*`・`n_written_*`，`tile_seconds`・`total_seconds` を足したもの．
`align_rule` は位置合わせを通した規則（`iou`・`precision`・`recall`）．通さなかったスライドは空．規則を記録する前に処理したスライドは，印に残した recipe の設定と指標に同じ規則を当てはめて求める
（印に recipe か指標がなければ空）．
`align_iou` は判定に使った IoU で，画像の組織の求め方 `sat`・`hue`・`loose`（`tiling.align.variants`）の IoU の最大（基準未満のときだけ，ペンを除いたマスクとの比較も加わる）．
`align_iou_sat`・`align_iou_hue`・`align_iou_loose` は求め方ごとの IoU，`align_iou_nopen` はペンを除いたマスクとの IoU の最大（基準未満のときだけ求めるので，それ以外は空），`align_variant` は最大だった組み合わせ．
彩度の大津の二値化だけで判定する規則は，`align_iou_sat >= tiling.mask_iou_min` で絞れば再現できる（`tiling.align.variants: [sat]` と `tiling.align.pen_free: false` を設定して走らせても同じ）．`exclude_reason` と `included` は，マニフェストの理由がなければ実行の理由で更新する．
`run_error`（実行時のエラー文）に混ざる作業ディレクトリとマスクの置き場のパスは，`<work-dir>`・`<masks-dir>` に置き換えて載せる（表と報告は公開用にコピーされる）．

実行時の除外理由: `download_failed`，`dims_mismatch`，`open_failed`，`mask_unreadable`，`mask_empty`，`mask_misaligned`，`color_check_failed`，`unsupported_color`，`tile_failed`，`tile_crashed`，`tile_timeout`，`no_plan`．
終了コード: 0 完了，1 失敗（想定外の例外．原因は `logs/run.log`），2 前提が足りない（manifest・plan が未実行，設定・計画の食い違い，別の run が動いている），3 GDC のファイル待ち，4 最後まで進んだが取り直せるかもしれない除外（`download_failed`・`open_failed`・`tile_failed`・`tile_crashed`・`tile_timeout`）が残っている，130 中断．
止まった理由は標準エラーだけでなく `logs/run.log` にも残る（取得のスレッドの失敗，タイル化・シャードの失敗，前提の不足を含む）．他のサブコマンドも，想定外の例外はログに残して終了コード 1 を返す．
`--retry-failed` は，完了したバッチで取得・読み出しに失敗して除外したスライド（`download_failed`，`open_failed`，`tile_failed`，`tile_crashed`，`tile_timeout`）を，元のバッチから外して新しいバッチにして取り直す．
`--max-batches N` は未完了のバッチを先頭から N 個だけ処理して止まる．

## gdc-download

```bash
pathssl-data gdc-download --work-dir <dir> [--connections 64] [--slide-id ID ...] [--limit N]
pathssl-data gdc-download --work-dir <dir> --slides FILE [--dest DIR] [--parallel-files N] [--passes N] [--pass-wait SEC] [--log FILE]
```

取得元が `gdc` の対象のスライド（通常は 0 枚）の SVS を `gdc/<slide_id>/<file_name>` に取る．1 ファイルを Range 要求で `gdc.download.chunk_bytes` ずつに区切って並列（既定 64 接続）に取り，
組み上げたファイルの md5 を GDC の `md5sum` と照合してから置き換える．済んでいるものは取り直さない．
通信やディスクの失敗・md5 の不一致で取れなかったスライドは，書きかけ（`.part`）を残さず，次のスライドへ進んで，最後に終了コード 1 を返す．
`--slides FILE` は，`included` や `source` にかかわらず FILE のスライド（1 行に 1 つのバーコードか slide_id．または `slide_id`・`barcode` の列のある CSV）をその順に取り，
`--dest`（既定は `gdc/`）の下に置いて，済んだスライドごとに `<slide_id>/DONE.json` を書く．FILE に `slides.parquet` にないスライドがあれば，何も取らずに終了コード 2 で止まる．
`--parallel-files N` は N 個のファイルを同時に取る（接続の総数は変わらず，1 ファイルあたり `connections // N` 本）．`--passes` が 2 以上なら，失敗したスライドを `--pass-wait` 秒待って取り直す．
`--log` はログの出力先（進捗の JSON は同じ場所の `<名前>-progress.json`）．

## idc-download

```bash
pathssl-data idc-download --work-dir <dir> --slides FILE --dest DIR [--streams N] [--limit N] [--log FILE]
```

FILE のスライド（`gdc-download --slides` と同じ書き方）について，`meta/idc_instances.parquet` の `download` が真のインスタンス（ピラミッドの各レベル）を
`<DIR>/<slide_id>/<instance_uuid>.dcm` に取る．`run` と同じ取得で（`idc.streams` 本のストリーム），1 ファイルずつ大きさと応答の `x-goog-hash` の md5 を確かめてから置き換える．
スライドの全ファイルが揃ったら `<slide_id>/DONE.json` を書く．済んでいるファイルは取り直さない．
取り直せば直るかもしれない失敗は，`download.pass_wait_s` だけ待って `download.slide_passes` 回まで取り直す．失敗が残れば終了コード 1，前提が足りなければ 2．

## report

```bash
pathssl-data report --work-dir <dir> [--pilot] [--name NAME]
```

`reports/<名前>/`（既定は `latest`）に `report.md`，`report.json`，`counts.csv`（split × magcode × プロジェクトの，選んだ枚数と書いた枚数），`exclusions.csv` を書く．
内容は，件数，JPEG のバイト数，シャードの数と大きさ，速度（取得の MB/s，ワーカー 1 つあたりのタイル数/秒．`--pilot` なら全スライドの所要時間の見積り），除外・失敗の表，
マスクの位置合わせの IoU の分布と低いスライド，位置合わせを通した規則の内訳，色の扱い．QC 画像は，倍率ごとにランダムな 8 × 8 のタイル（`qc_grid_<magcode>.jpg`）と，
3 枚のスライドのサムネイルにマスクの値と選んだタイルの枠を重ねた図（`overlay_<バーコード>.jpg`）．

## publish

```bash
pathssl-data publish --work-dir <dir> --publish-dir <dir> [--pilot] [--report NAME ...] [--dry-run]
```

小さなメタデータだけを `--publish-dir` にコピーし，データの出典とライセンス（TCGA のスライド，GrandQC のマスクと，そこから作った画像・列）を書いた `NOTICE.md` を毎回置く: `slides.parquet`，`caps.json`，`plan_summary.*`，`manifest.json`，`tiles/**/*.parquet`，`reports/` の下．
シャード・生データ・一時出力・状態・マスクの値などは決してコピーしない（拡張子で断り，200 MB を超えるファイルは飛ばす．公開先がシャードなどのディレクトリの中なら止まる）．
コピーする前に，テキストと Parquet の文字列の列に作業ディレクトリ・マスクの置き場のパスが書かれていないかを調べ，あれば何もコピーしない（終了コード 2）．
